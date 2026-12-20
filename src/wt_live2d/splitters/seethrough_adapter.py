"""Bridge to a separately configured local See-through checkout."""
from collections import deque
import json
import math
import os
from pathlib import Path
import re
import subprocess
from typing import get_args

import cv2
import numpy as np
from PIL import Image, ImageChops

from ..postprocess.edge_cleaner import solve_reference_matte
from ..postprocess.psd_builder import staging_directory
from ..schema.project import LayerManifest, LayerSpec, LayerRole
from ..schema.split import SplitRunReport
from .base import write_json

HEAD_PASS_ROLES = frozenset({"face", "eye", "mouth", "hair_front"})


def _role(name):
    tokens = re.split(r"[^a-z]+", name.lower())
    if {"eyewear", "headwear", "earwear", "neckwear", "objects"}.intersection(tokens):
        return "accessory"
    normalized = "_" + "_".join(tokens) + "_"
    for role in sorted(get_args(LayerRole), key=len, reverse=True):
        if role not in ("base", "other") and f"_{role}_" in normalized:
            return role
    for pattern, role in (
        ("eye|iris|irid|pupil|brow|lash|目|眼", "eye"), ("mouth|lip|口", "mouth"),
        ("bang|front.hair|hairf|前髪|前发|刘海", "hair_front"),
        ("back.hair|rear.hair|hairb|後ろ髪|後髪|后发", "hair_back"),
        ("face|顔|脸", "face"),
        ("body|torso|neck|topwear|bottomwear|legwear|footwear|handwear|体", "body"),
    ):
        if re.search(pattern, name, re.I):
            return role
    return "base" if "base" in tokens else "other"


def _reference_mask(source):
    # Keep matte solving and every IoU evaluation on the same bounded grid.
    w, h = source.size
    factor = min(1., 512 / max(w, h))
    size = max(1, round(w * factor)), max(1, round(h * factor))
    if "A" in source.getbands() or "transparency" in source.info:
        alpha = (source if "A" in source.getbands() else source.convert("RGBA")).getchannel("A")
        if alpha.getextrema()[0] < 250:
            return (np.asarray(alpha.resize(size, Image.Resampling.NEAREST)) >= 16).astype(np.uint8)
    small = source.resize(size, Image.Resampling.NEAREST).convert("RGBA")
    try:
        return (solve_reference_matte(np.asarray(small))[0] > 0).astype(np.uint8)
    except ValueError:
        return None


def _align_square(alpha, target, canvas, default):
    """Fit a uniform scale and crop offsets in original reference pixels."""
    th, tw = target.shape
    area = cv2.countNonZero(target)
    if not .01 <= area / target.size < .98:
        return default
    mask = (np.asarray(alpha) >= 16).astype(np.uint8)
    x, y, width, height = cv2.boundingRect(mask)
    if not width or not height:
        return default
    dx, dy = tw / canvas[0], th / canvas[1]
    left, top, rw, rh = cv2.boundingRect(target)
    rx, ry = rw / dx / width, rh / dy / height
    if abs(rx / ry - 1) > .15:
        return default

    def score(sx, sy, ox, oy):
        # OpenCV samples pixel centers. Offsets are subtracted by the exporter.
        matrix = np.array([[sx * dx, 0, (.5 * sx - ox) * dx - .5],
                           [0, sy * dy, (.5 * sy - oy) * dy - .5]])
        warped = cv2.warpAffine(mask, matrix, (tw, th), flags=cv2.INTER_NEAREST)
        overlap = cv2.countNonZero(cv2.bitwise_and(warped, target))
        return overlap / (area + cv2.countNonZero(warped) - overlap)

    initial = score(*default)
    if initial >= .88:
        return default
    best, transform = -1., default

    def consider(scale, ox, oy):
        nonlocal best, transform
        candidate = scale, scale, round(ox), round(oy)
        iou = score(*candidate)
        if iou > best:
            best, transform = iou, candidate

    for scale in (ry, rx, math.sqrt(rx * ry)):
        for u in (.5, 0, 1):
            for v in (.5, 0, 1):
                consider(scale, (x + u * width) * scale - (left + u * rw) / dx,
                         (y + v * height) * scale - (top + v * rh) / dy)

    # Adjust scale about the foreground center, then refine each translation.
    cx, cy = x + width / 2, y + height / 2
    for step in (8, 4, 2, 1, .5, .25):
        scale, _, ox, oy = transform
        delta = step / max(width * dx, height * dy)
        for ds in (-delta, delta):
            if scale + ds > 0:
                consider(scale + ds, ox + ds * cx, oy + ds * cy)
        scale, _, ox, oy = transform
        for sign in (-1, 1):
            consider(scale, ox + sign * step / dx, oy)
        scale, _, ox, oy = transform
        for sign in (-1, 1):
            consider(scale, ox, oy + sign * step / dy)
    return transform if best >= max(.75, initial + .05) else default


def _unpack(psd_path, image_path, root, plan, allow_proportional_rescale, *, crop_box=None):
    from psd_tools import PSDImage
    from psd_tools.constants import BlendMode

    psd = PSDImage.open(psd_path)
    with Image.open(image_path) as source:
        canvas = source.size
        target = None
        if (allow_proportional_rescale and crop_box is None and psd.width == psd.height
                and psd.size != canvas):
            target = _reference_mask(source)
    w, h = canvas
    directory = "seethrough_layers"
    if crop_box is not None:
        left, top, side = crop_box
        if side <= 0:
            raise ValueError("Head crop size must be positive")
        w = h = side
        directory = "seethrough_head_layers"
    pw, ph = psd.size
    ox = oy = 0
    if (pw, ph) == (w, h):
        sx = sy = 1.0
    elif not allow_proportional_rescale:
        raise ValueError("See-through PSD and reference dimensions differ")
    elif abs(pw * h - ph * w) * 20 <= ph * w:
        sx, sy = w / pw, h / ph
    elif pw == ph:
        # Undo center_square_pad_resize in the original padded canvas coordinates.
        sz = max(w, h)
        sx = sy = sz / pw
        ox, oy = (sz - w) // 2, (sz - h) // 2
    else:
        raise ValueError("See-through PSD and reference dimensions differ")
    if crop_box is not None:
        ox -= left
        oy -= top
    modes = {BlendMode.NORMAL: "normal", BlendMode.MULTIPLY: "multiply",
             BlendMode.LINEAR_DODGE: "linear_dodge", BlendMode.SCREEN: "screen",
             BlendMode.OVERLAY: "overlay"}
    layers = []
    roles = {part.id: part.role for part in plan.layers_front_to_back} if plan else {}
    (root / directory).mkdir(parents=True, exist_ok=True)

    union = Image.new("L", psd.size) if target is not None else None
    pending = deque()

    def export(spec, pixels):
        spec.left = round(spec.left * sx) - ox
        spec.top = round(spec.top * sy) - oy
        if sx != 1.0 or sy != 1.0:
            size = (max(1, round(pixels.width * sx)), max(1, round(pixels.height * sy)))
            pixels = pixels.resize(size, Image.Resampling.LANCZOS)
        pixels.save(root / spec.image_path)

    def visit(group, prefix="", opacity=1.0):
        for layer in group:
            name = layer.name.strip() or "Unnamed"
            alpha = opacity * layer.opacity / 255
            if layer.is_group():
                visit(layer, prefix + name.replace("/", "_") + "/", alpha)
                continue
            if crop_box is not None and _role(name) not in HEAD_PASS_ROLES:
                continue
            pixels = layer.topil()
            if pixels is None and layer.width == layer.height == 0:
                continue
            if pixels is None or layer.blend_mode not in modes:
                raise RuntimeError(f"Unsupported PSD layer: {name}")
            key = stem = re.sub(r"[^\w-]", "_", name)
            suffix = 1
            while any(s.id == key for s in layers):
                suffix += 1
                key = f"{stem}_{suffix}"
            filename = f"{directory}/{len(layers):04d}.png"
            if pixels.mode != "RGBA":
                pixels = pixels.convert("RGBA")
            layers.append(LayerSpec(
                id=key, name=name, group=prefix.rstrip("/") or None,
                image_path=filename, left=layer.left, top=layer.top,
                z_index=len(layers), opacity=alpha, visible=layer.is_visible(),
                blend_mode=modes[layer.blend_mode], role=roles.get(key, _role(name)),
            ))

            if union is None:
                export(layers[-1], pixels)
            else:
                pending.append(pixels)
                if layers[-1].visible and alpha > 0:
                    channel = pixels.getchannel("A")
                    union.paste(ImageChops.lighter(union.crop(layer.bbox), channel), layer.bbox)

    visit(psd)
    if union is not None:
        sx, sy, ox, oy = _align_square(union, target, canvas, (sx, sy, ox, oy))
        for spec in layers:
            export(spec, pending.popleft())
    if not layers:
        raise RuntimeError("See-through PSD contains no valid pixel layers")
    w, h = canvas
    return LayerManifest(canvas_width=w, canvas_height=h,
                         reference_image=str(Path(image_path).resolve()), layers=layers)


def _fine_files(root, plan):
    return {p.id: f"layers/{p.id}.png" for p in plan.layers_front_to_back
            if (root / "layers" / f"{p.id}.png").is_file()}


def _write_fine_manifest(root, plan, image_path, w, h, files):
    fine = plan.to_layer_manifest(w, h, Path(image_path).resolve(), files)
    base = root / "seethrough_manifest.json"
    if base.is_file():
        path = root / "fine_manifest.json"
        write_json(path, fine.model_dump())
        merge_hybrid_layers(base, path, root, project_only=True)
        return True
    write_json(root / "manifest.json", fine.model_dump())
    return False


def unpack_seethrough_psd(psd_path, source_image_path, work_dir, plan=None, *,
                           allow_proportional_rescale=True) -> SplitRunReport:
    root = Path(work_dir).resolve()
    base = _unpack(psd_path, source_image_path, root, plan, allow_proportional_rescale)
    write_json(root / "seethrough_manifest.json", base.model_dump())
    files = {}
    if plan is not None:
        write_json(root / "plan.json", plan.model_dump())
        files = _fine_files(root, plan)
    path = root / "manifest.json"
    if files:
        _write_fine_manifest(root, plan, source_image_path, base.canvas_width, base.canvas_height, files)
        manifest = LayerManifest.model_validate_json(path.read_bytes())
    else:
        write_json(path, base.model_dump())
        manifest = base
    report = SplitRunReport(backend="hybrid" if files else "seethrough",
                            plan_path=str(root / "plan.json") if plan else "",
                            manifest_path=str(path), generated_layers=[s.id for s in manifest.layers],
                            skipped_cached_layers=[], failed_layers={})
    write_json(root / "split_report.json", report.model_dump())
    return report


def unpack_seethrough_head_psd(head_psd_path, source_image_path, crop_box, work_dir, *,
                               allow_proportional_rescale=True) -> Path:
    root = Path(work_dir).resolve()
    head = _unpack(head_psd_path, source_image_path, root, None, allow_proportional_rescale,
                   crop_box=crop_box)
    path = root / "seethrough_head_manifest.json"
    base = root / "seethrough_manifest.json"
    fine = root / "fine_manifest.json"
    if base.is_file():
        # A plan can assign a peripheral role to an otherwise facial PSD name.
        original = LayerManifest.model_validate_json(base.read_bytes())
        protected = {s.id for s in original.layers if s.role not in HEAD_PASS_ROLES}
        used = {s.id for s in original.layers + head.layers}
        for layer in head.layers:
            if layer.id in protected:
                while layer.id in used:
                    layer.id = "head_" + layer.id
                used.add(layer.id)
    write_json(path, head.model_dump())
    if base.is_file():
        merged = merge_hybrid_layers(base, path, root, project_only=True)
        base.write_bytes(merged.read_bytes())
        if fine.is_file():
            merge_hybrid_layers(base, fine, root, project_only=True)
    return path


def run_seethrough_split(image_path, plan, work_dir, *, python_exe=None, repo_dir=None,
                         extra_args=None, head_pass: bool = False) -> SplitRunReport:
    python = Path(python_exe if python_exe is not None else os.getenv("SEETHROUGH_PYTHON", ""))
    repo_dir = repo_dir if repo_dir is not None else os.getenv("SEETHROUGH_REPO")
    repo = Path(repo_dir or ".").resolve()
    script = repo / "inference/scripts/inference_psd.py"
    if not python.is_file() or not repo_dir or not script.is_file():
        raise RuntimeError("Set SEETHROUGH_PYTHON to a Python executable and SEETHROUGH_REPO "
                           "to a checkout containing inference/scripts/inference_psd.py")
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    def infer(input_path, tmp):
        output = tmp / "result.psd"
        args = extra_args
        if args is None and "SEETHROUGH_ARGS" in os.environ:
            args = json.loads(os.environ["SEETHROUGH_ARGS"])
        if args is None:
            code = script.read_text(encoding="utf-8")
            if "--srcp" in code and "--save_dir" in code:
                args = ["--srcp", "{input}", "--save_dir", "{out_dir}", "--resolution", "1024",
                        "--save_to_psd", "--tblr_split", "--group_offload", "--disable_progressbar"]
            else:
                args = ["--input", "{input}", "--output", "{output}"]
        env = os.environ.copy()
        if (repo / ".hf_cache").is_dir():
            env.setdefault("HF_HOME", str(repo / ".hf_cache"))
        if not isinstance(args, list) or not all(isinstance(v, str) for v in args):
            raise ValueError("SEETHROUGH_ARGS must be a JSON array of strings")
        argv = [v.replace("{input}", str(Path(input_path).resolve()))
                .replace("{output}", str(output)).replace("{out_dir}", str(tmp)) for v in args]
        try:
            subprocess.run([str(python.resolve()), str(script.resolve()), *argv],
                           cwd=repo, check=True, env=env)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"See-through exited with code {exc.returncode}") from exc
        results = [p for p in tmp.rglob("*.psd") if p.is_file() and not p.stem.endswith("_depth")]
        if len(results) != 1:
            raise RuntimeError(f"See-through must produce one color PSD, found {len(results)}. "
                               "Check SEETHROUGH_ARGS")
        return results[0]

    with staging_directory(root) as tmp:
        result = infer(image_path, tmp)
        report = unpack_seethrough_psd(result, image_path, root, plan)
        result.replace(root / "seethrough_raw.psd")
    if head_pass:
        from .image_ops import compute_auto_fit_crops, compute_crop_box, extract_square_crop

        with staging_directory(root) as tmp:
            with Image.open(image_path) as image:
                source = image.convert("RGBA")
            crops = plan.recommended_crops if plan else compute_auto_fit_crops(source)
            box = compute_crop_box(crops.head_crop, *source.size)
            fill = (0, 0, 0, 0) if source.getextrema()[3][0] < 255 else (255, 255, 255, 255)
            crop = tmp / "head.png"
            Image.fromarray(extract_square_crop(source, box, fill)).save(crop)
            raw = root / "seethrough_head_raw.psd"
            infer(crop, tmp).replace(raw)
            unpack_seethrough_head_psd(raw, image_path, box, root)
        manifest = LayerManifest.model_validate_json(Path(report.manifest_path).read_bytes())
        report.generated_layers = [s.id for s in manifest.layers]
        if (root / "fine_manifest.json").is_file():
            report.backend = "hybrid"
        write_json(root / "split_report.json", report.model_dump())
    return report


def merge_hybrid_layers(base_manifest_path, override_manifest_path, out_dir, *, project_only=False) -> Path:
    root = Path(out_dir)
    project = root.resolve()

    def load(filename):
        path = Path(filename)
        manifest = LayerManifest.model_validate_json(path.read_bytes())
        manifest.reference_image = str((path.parent / manifest.reference_image).resolve())
        for layer in manifest.layers:
            image = (path.parent / layer.image_path).resolve()
            if project_only and not image.is_relative_to(project):
                raise ValueError("Hybrid layer outside project")
            layer.image_path = image.relative_to(project).as_posix() if project_only else str(image)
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
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "manifest.json", base.model_dump())
    return root / "manifest.json"
