"""NB3 generation using sayaka-aiart/Live2D-Parts-Splitter templates (MIT)."""
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor

from ..schema.split import NineViewReport, RecommendedCrops, SplitPlan, SplitRunReport
from . import image_ops as ops
from .base import load_mit_presets, preset_part, write_json
from .gemini_client import FatalGenerationError, GeminiClientProtocol

IMAGE_MODEL = "gemini-nano-banana-3"
PLANNER_MODEL = "gemini-4-neon"


def _read(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGBA"))


def _png(array):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue()


def _decode(data, size):
    with Image.open(BytesIO(data)) as image:
        return np.array(image.convert("RGBA").resize(size, Image.Resampling.LANCZOS))


def build_preset_plan(image_path) -> SplitPlan:
    records = load_mit_presets()["universal_59_layers_front_to_back"]
    return SplitPlan(recommended_crops=ops.compute_auto_fit_crops(_read(image_path)),
                     layers_front_to_back=[preset_part(row) for row in records])


def plan_with_gemini(client: GeminiClientProtocol | None, image_path, *, mode="preset",
                     intent="", planner_model=PLANNER_MODEL) -> SplitPlan:
    if mode == "preset":
        return build_preset_plan(image_path)
    if mode != "dynamic" or client is None:
        raise ValueError("dynamic planning requires a Gemini client and mode=dynamic")
    prompt = (
        "Plan a high-articulation Live2D split, front to back. Provide unique filename-safe "
        "IDs, anatomical roles, detailed isolation and occluded fill instructions. Separate "
        "left/right eyes, lids, pupils, lips, hair strands, shadows and highlights. "
        "Crop x_norm/y_norm are centers divided by width/height, size_norm is square side "
        "divided by the longer dimension. Select a key color absent from the character. "
        f"User intent: {intent}"
    )
    result = client.plan_json(planner_model, prompt, _png(_read(image_path)), SplitPlan)
    return SplitPlan.model_validate(result)


def _on_background(source, fill):
    image = Image.fromarray(source)
    return np.asarray(Image.alpha_composite(Image.new("RGBA", image.size, fill), image))


def convert_to_apose(client, image_path, output_path, *, chroma_key_hex="#00FF00",
                     image_model=IMAGE_MODEL, image_size="2K") -> Path:
    source = _on_background(_read(image_path), ImageColor.getcolor(chroma_key_hex, "RGBA"))
    h, w = source.shape[:2]
    prompt = load_mit_presets()["templates"]["apose"].format(bg_hex=chroma_key_hex)
    data = client.generate_image(image_model, prompt, [_png(source)], transparent=False,
                                 aspect_ratio=ops.choose_aspect_ratio(w, h), image_size=image_size)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ops.chroma_key_to_rgba(_decode(data, (w, h)), chroma_key_hex)).save(out)
    return out


def _hash(data):
    return hashlib.sha256(data).hexdigest()


class _Cache:
    def __init__(self, path):
        self.path = path
        self.records = json.loads(path.read_bytes()) if path.exists() else {}

    def hit(self, key, params, output):
        record = self.records.get(key)
        return (record and record["params"] == params and output.is_file()
                and record["sha256"] == _hash(output.read_bytes()))

    def save(self, key, params, output, pixels):
        data = _png(pixels)
        output.write_bytes(data)
        self.records[key] = {"params": params, "sha256": _hash(data)}
        write_json(self.path, self.records)


def _matte(rgba, blend, native, key):
    if blend == "multiply":
        return ops.white_bg_shadow_to_rgba(rgba[..., :3])
    if blend in ("linear_dodge", "screen"):
        return ops.black_bg_highlight_to_rgba(rgba[..., :3])
    return ops.clean_native_alpha(rgba, 16) if native else ops.chroma_key_to_rgba(rgba, key)


def _request_parts(part, plan, source, hair, templates, native, remove_front):
    h, w = source.shape[:2]
    key = plan.chroma_key_hex
    effective_transparent = bool(native and part.blend_mode == "normal")
    fill = (0, 0, 0, 0) if effective_transparent else ImageColor.getcolor(key, "RGBA")
    if not effective_transparent:
        source = _on_background(source, fill)
    rear = part.id == "057_hair_back" or part.role == "hair_back"
    if rear and remove_front and hair:
        source = ops.build_rear_hair_reference(source, map(_read, hair), fill)
    box = None
    if part.crop_source != "full_body":
        box = ops.compute_crop_box(getattr(plan.recommended_crops, part.crop_source), w, h)
        source = ops.extract_square_crop(source, box, fill)
    template = "transparent" if effective_transparent else "normal"
    if rear:
        template = "rear_hair"
    if part.blend_mode in ("multiply", "linear_dodge", "screen"):
        template = "multiply" if part.blend_mode == "multiply" else "linear_dodge"
    prompt = templates[template].format(
        task=part.part_task, inpaint=part.inpaint_instruction, bg_hex=key,
        background="fully transparent pixels" if effective_transparent else f"solid {key}",
    )
    return source, box, prompt, effective_transparent


def run_nb3_split(client: GeminiClientProtocol, image_path, plan: SplitPlan, work_dir, *,
                  native_alpha=True, remove_front_hair_for_back=True, layer_ids=None,
                  force=False, image_model=IMAGE_MODEL, strict_fail=False) -> SplitRunReport:
    native_alpha = native_alpha and getattr(client, "supports_native_alpha", True)
    selected = None if layer_ids is None else set(layer_ids)
    if selected is not None and (not selected or selected - {p.id for p in plan.layers_front_to_back}):
        raise ValueError("empty or unknown layer IDs")
    source = _read(image_path)
    h, w = source.shape[:2]
    root = Path(work_dir)
    (root / "layers").mkdir(parents=True, exist_ok=True)
    cache = _Cache(root / "split_cache.json")
    templates = load_mit_presets()["templates"]
    report = SplitRunReport(backend="nb3", plan_path=str(root / "plan.json"),
                            manifest_path=str(root / "manifest.json"), generated_layers=[],
                            skipped_cached_layers=[], failed_layers={})
    write_json(Path(report.plan_path), plan.model_dump())
    files, hair = {}, []
    for part in plan.layers_front_to_back:
        key = part.id
        path = root / "layers" / f"{key}.png"
        try:
            ref, box, prompt, transparent = _request_parts(
                part, plan, source, hair, templates, native_alpha, remove_front_hair_for_back)
            rh, rw = ref.shape[:2]
            size = ops.choose_api_image_size(max(rh, rw), part.api_image_size, part.blend_mode)
            data = _png(ref)
            params = dict(prompt_hash=_hash(prompt.encode()), ref_hash=_hash(data),
                          image_size=size, native_alpha=native_alpha, model=image_model,
                          box=list(box) if box else None, canvas=[w, h], blend=part.blend_mode)
            rerun = force if selected is None else key in selected
            if not rerun and cache.hit(key, params, path):
                report.skipped_cached_layers.append(key)
            elif selected is not None and not rerun:
                # Keep existing layers without marking stale references as current.
                if not path.is_file():
                    continue
            else:
                result = client.generate_image(
                    image_model, prompt, [data], aspect_ratio=ops.choose_aspect_ratio(rw, rh),
                    image_size=size, transparent=transparent)
                pixels = _matte(_decode(result, (rw, rh)), part.blend_mode,
                                transparent, plan.chroma_key_hex)
                if box:
                    pixels = ops.paste_crop_to_canvas(pixels, box, w, h)
                cache.save(key, params, path, pixels)
                report.generated_layers.append(key)
            files[key] = path.relative_to(root).as_posix()
            if part.role == "hair_front" or key in ("001_hat", "002_hairpins", "003_ahoge"):
                hair.append(path)
        except Exception as exc:
            report.failed_layers[key] = str(exc)
            if strict_fail or isinstance(exc, FatalGenerationError):
                break
    if files:
        manifest = plan.to_layer_manifest(w, h, Path(image_path).resolve(), files)
        write_json(Path(report.manifest_path), manifest.model_dump())
    write_json(root / "split_report.json", report.model_dump())
    if not files or (strict_fail and report.failed_layers):
        raise RuntimeError(f"NB3 split failed: {report.failed_layers}")
    return report


def build_ref8_anatomy_cues(direction, ax, ay):
    cues = [direction["description"].format(ax=ax, ay=ay)]
    if direction["sx"]:
        cues.append("Shift the nose with yaw, foreshorten the far eye and expose the near ear.")
    if direction["sy"] > 0:
        cues.append("Show the underside of the chin and shorten the visible forehead.")
    elif direction["sy"] < 0:
        cues.append("Reveal the crown and foreshorten the chin below the mouth.")
    return " ".join(cues)


def generate_nine_view_sheet(client, image_path, crops: RecommendedCrops, out_dir, *,
                             angle_x=30, angle_y=20, chroma_key_hex="#00FF00", cell_size=512,
                             force=False, image_model=IMAGE_MODEL) -> NineViewReport:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    cache = _Cache(root / "nine_cache.json")
    presets = load_mit_presets()
    directions = {d["key"]: d for d in presets["ref8_directions"]}
    parents = presets["ref8_diagonal_parents"]
    source = _read(image_path)
    h, w = source.shape[:2]
    box = ops.compute_crop_box(crops.head_crop, w, h)
    fill = ImageColor.getcolor(chroma_key_hex, "RGBA")
    center = ops.extract_square_crop(_on_background(source, fill), box, fill)
    views = {"c": root / "c.png"}
    views["c"].write_bytes(_png(center))
    size = ops.choose_api_image_size(box[2])
    for key in ("l", "r", "u", "d", "ul", "ur", "dl", "dr"):
        direction = directions[key]
        x, y = direction["sx"] * angle_x, direction["sy"] * angle_y
        template = "head_8dir_diagonal" if key in parents else "head_8dir"
        prompt = presets["templates"][template].format(
            ax_signed=x, ay_signed=y, bg_hex=chroma_key_hex,
            anatomy_cues=build_ref8_anatomy_cues(direction, angle_x, angle_y),
            axis_lock_rule="Zero pitch and roll." if x else "Zero yaw and roll.",
        )
        refs = [views[k].read_bytes() for k in ["c", *parents.get(key, [])]]
        params = dict(prompt_hash=_hash(prompt.encode()), refs=list(map(_hash, refs)),
                      model=image_model, image_size=size)
        views[key] = root / f"{key}.png"
        if force or not cache.hit(key, params, views[key]):
            data = client.generate_image(image_model, prompt, refs, aspect_ratio="1:1",
                                         image_size=size, transparent=False)
            cache.save(key, params, views[key], _decode(data, (box[2], box[2])))
    sheet = root / "nine_view_sheet.png"
    ops.stitch_nine_view_sheet({k: _read(v) for k, v in views.items()}, cell_size).save(sheet)
    return NineViewReport(angle_x=angle_x, angle_y=angle_y, center_path=str(views["c"]),
                          views={k: str(v) for k, v in views.items()}, sheet_path=str(sheet))
