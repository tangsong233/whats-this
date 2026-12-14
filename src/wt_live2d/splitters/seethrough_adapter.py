"""Bridge to a separately configured local See-through checkout."""
import json
import os
from pathlib import Path
import re
import subprocess
from typing import get_args

from PIL import Image

from ..postprocess.psd_builder import staging_directory
from ..schema.project import LayerManifest, LayerSpec, LayerRole
from ..schema.split import SplitRunReport
from .base import write_json


def _role(name):
    tokens = re.split(r"[^a-z]+", name.lower())
    normalized = "_" + "_".join(tokens) + "_"
    for role in sorted(get_args(LayerRole), key=len, reverse=True):
        if role not in ("base", "other") and f"_{role}_" in normalized:
            return role
    for pattern, role in (
        ("eye|iris|pupil|brow|lash|目|眼", "eye"), ("mouth|lip|口", "mouth"),
        ("bang|front.hair|前髪|前发|刘海", "hair_front"),
        ("back.hair|rear.hair|後ろ髪|後髪|后发", "hair_back"),
        ("face|顔|脸", "face"), ("body|torso|体", "body"),
    ):
        if re.search(pattern, name, re.I):
            return role
    return "base" if "base" in tokens else "other"


def _unpack(psd_path, image_path, root, plan):
    from psd_tools import PSDImage
    from psd_tools.constants import BlendMode

    psd = PSDImage.open(psd_path)
    with Image.open(image_path) as source:
        if psd.size != source.size:
            raise ValueError("See-through PSD and reference dimensions differ")
    modes = {BlendMode.NORMAL: "normal", BlendMode.MULTIPLY: "multiply",
             BlendMode.LINEAR_DODGE: "linear_dodge", BlendMode.SCREEN: "screen",
             BlendMode.OVERLAY: "overlay"}
    layers = []
    roles = {part.id: part.role for part in plan.layers_front_to_back}
    (root / "layers").mkdir(parents=True, exist_ok=True)

    def visit(group, prefix="", opacity=1.0):
        for layer in group:
            name = layer.name.strip() or "Unnamed"
            alpha = opacity * layer.opacity / 255
            if layer.is_group():
                visit(layer, prefix + name.replace("/", "_") + "/", alpha)
                continue
            pixels = layer.topil()
            if pixels is None or layer.blend_mode not in modes:
                raise RuntimeError(f"Unsupported PSD layer: {name}")
            key = stem = re.sub(r"[^\w-]", "_", name)
            suffix = 1
            while any(s.id == key for s in layers):
                suffix += 1
                key = f"{stem}_{suffix}"
            filename = f"layers/{len(layers):04d}.png"
            pixels.convert("RGBA").save(root / filename)
            layers.append(LayerSpec(
                id=key, name=name, group=prefix.rstrip("/") or None,
                image_path=filename, left=layer.left, top=layer.top,
                z_index=len(layers), opacity=alpha, visible=layer.is_visible(),
                blend_mode=modes[layer.blend_mode], role=roles.get(key, _role(name)),
            ))

    visit(psd)
    return LayerManifest(canvas_width=psd.width, canvas_height=psd.height,
                         reference_image=str(Path(image_path).resolve()), layers=layers)


def run_seethrough_split(image_path, plan, work_dir) -> SplitRunReport:
    python = Path(os.getenv("SEETHROUGH_PYTHON", ""))
    repo = Path(os.getenv("SEETHROUGH_REPO", ""))
    script = repo / "inference/scripts/inference_psd.py"
    if not python.is_file() or not os.getenv("SEETHROUGH_REPO") or not script.is_file():
        raise RuntimeError("Set SEETHROUGH_PYTHON to a Python executable and SEETHROUGH_REPO "
                           "to a checkout containing inference/scripts/inference_psd.py")
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with staging_directory(root) as tmp:
        output = tmp / "result.psd"
        args = json.loads(os.getenv("SEETHROUGH_ARGS", '["--input","{input}","--output","{output}"]'))
        if not isinstance(args, list) or not all(isinstance(v, str) for v in args):
            raise ValueError("SEETHROUGH_ARGS must be a JSON array of strings")
        argv = [v.replace("{input}", str(Path(image_path).resolve()))
                .replace("{output}", str(output)).replace("{out_dir}", str(tmp)) for v in args]
        try:
            subprocess.run([str(python.resolve()), str(script.resolve()), *argv],
                           cwd=repo, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"See-through exited with code {exc.returncode}") from exc
        results = list(tmp.rglob("*.psd"))
        if len(results) != 1:
            raise RuntimeError("See-through must produce one PSD. Check SEETHROUGH_ARGS")
        manifest = _unpack(results[0], image_path, root, plan)
    write_json(root / "plan.json", plan.model_dump())
    write_json(root / "manifest.json", manifest.model_dump())
    return SplitRunReport(backend="seethrough", plan_path=str(root / "plan.json"),
                          manifest_path=str(root / "manifest.json"),
                          generated_layers=[s.id for s in manifest.layers],
                          skipped_cached_layers=[], failed_layers={})


def merge_hybrid_layers(base_manifest_path, override_manifest_path, out_dir) -> Path:
    def load(filename):
        path = Path(filename)
        manifest = LayerManifest.model_validate_json(path.read_bytes())
        manifest.reference_image = str((path.parent / manifest.reference_image).resolve())
        for layer in manifest.layers:
            layer.image_path = str((path.parent / layer.image_path).resolve())
        manifest.layers.sort(key=lambda s: s.z_index)
        return manifest

    base, override = load(base_manifest_path), load(override_manifest_path)
    if (base.canvas_width, base.canvas_height) != (override.canvas_width, override.canvas_height):
        raise ValueError("hybrid canvas dimensions differ")
    by_id = {s.id: s for s in override.layers}
    base_ids = {s.id for s in base.layers}
    by_role = {}
    for layer in override.layers:
        if layer.id not in base_ids and layer.role != "other":
            by_role.setdefault(layer.role, []).append(layer)
    merged, replaced = [], set()
    for layer in base.layers:
        if layer.id in by_id:
            merged.append(by_id[layer.id])
        elif layer.role in by_role:
            if layer.role not in replaced:
                merged.extend(by_role[layer.role])
                replaced.add(layer.role)
        else:
            merged.append(layer)
    used = {s.id for s in merged}
    merged.extend(s for s in override.layers if s.id not in used)
    for index, layer in enumerate(merged):
        layer.z_index = index
    base.layers = merged
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "manifest.json", base.model_dump())
    return root / "manifest.json"
