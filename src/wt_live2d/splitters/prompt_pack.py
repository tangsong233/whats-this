"""Offline handoff between NB3 plans and browser image editors."""
import json
import re
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageColor

from ..schema.split import NineViewReport, SplitPlan, SplitRunReport
from . import image_ops as ops
from .base import load_mit_presets, write_json
from .nb3_splitter import _matte, _on_background, _png, _read, _request_parts, build_ref8_anatomy_cues

_TEMPLATES = load_mit_presets()["templates"]
_CROPS = ("face_zoom", "head_crop", "upper_crop", "lower_crop")


def _key(plan, override):
    key = plan.chroma_key_hex if override is None else override
    if key not in ("#00FF00", "#FF00FF"):
        raise ValueError("unsupported chroma key")
    return key


def _box(plan, part, w, h):
    if part.crop_source != "full_body":
        return ops.compute_crop_box(getattr(plan.recommended_crops, part.crop_source), w, h)


def build_prompt_entries(plan: SplitPlan, canvas_width: int, canvas_height: int, *,
                         rear_hair_ref_available: bool = False, chroma_key_hex: str | None = None) -> list[dict]:
    key = _key(plan, chroma_key_hex)
    entries = []
    rear_crop = None
    for part in plan.layers_front_to_back:
        box = _box(plan, part, canvas_width, canvas_height)
        w, h = (box[2], box[2]) if box else (canvas_width, canvas_height)
        rear = part.id == "057_hair_back" or part.role == "hair_back"
        ref = part.crop_source
        if rear and rear_hair_ref_available:
            # One masked reference can only serve layers in the same coordinate frame.
            rear_crop = rear_crop or part.crop_source
            if rear_crop == part.crop_source:
                ref = "rear_hair_ref"
        template = "rear_hair" if rear else "normal"
        notes = f"保持位置和构图，背景用纯色 {key}，导入选 auto。"
        if part.blend_mode == "multiply":
            template = "multiply"
            notes = "白底阴影选 auto，透明 PNG 选 alpha。"
        elif part.blend_mode in ("linear_dodge", "screen"):
            template = "linear_dodge"
            notes = "黑底高光选 auto，透明 PNG 选 alpha。"
        fields = dict(task=part.part_task, inpaint=part.inpaint_instruction, bg_hex=key)
        chroma = _TEMPLATES[template].format(**fields, background=f"solid {key}")
        native = _TEMPLATES["rear_hair" if rear else "transparent"].format(
            **fields, background="fully transparent pixels")
        entries.append(dict(
            id=part.id, name=part.name, group=part.group, role=part.role,
            crop_source=part.crop_source, blend_mode=part.blend_mode, ref_key=ref,
            box=list(box) if box else None, expected_filename=f"{part.id}.png",
            aspect_ratio=ops.choose_aspect_ratio(w, h),
            recommended_size=ops.choose_api_image_size(max(w, h), part.api_image_size, part.blend_mode),
            prompt_chroma=chroma, prompt_transparent=native, notes=notes))
    return entries


@contextmanager
def _atomic(path):
    temp = path.with_name(f".{uuid4().hex}.tmp")
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


_DIRECTIONS = ("l", "r", "u", "d", "ul", "ur", "dl", "dr")


def build_nine_view_entries(plan: SplitPlan, canvas_width: int, canvas_height: int, *,
                            angle_x: int = 30, angle_y: int = 20, chroma_key_hex: str | None = None) -> list[dict]:
    bg = _key(plan, chroma_key_hex)
    box = ops.compute_crop_box(plan.recommended_crops.head_crop, canvas_width, canvas_height)
    presets = load_mit_presets()
    directions = {d["key"]: d for d in presets["ref8_directions"]}
    parents = presets["ref8_diagonal_parents"]
    labels = (f"左转 (-{angle_x}°)", f"右转 (+{angle_x}°)", f"抬头 (+{angle_y}°)", f"低头 (-{angle_y}°)",
              "左上", "右上", "左下", "右下")
    entries = []
    for key, label in zip(_DIRECTIONS, labels):
        direction = directions[key]
        x, y = direction["sx"] * angle_x, direction["sy"] * angle_y
        template = "head_8dir_diagonal" if key in parents else "head_8dir"
        prompt = _TEMPLATES[template].format(
            ax_signed=x, ay_signed=y, bg_hex=bg,
            anatomy_cues=build_ref8_anatomy_cues(direction, angle_x, angle_y),
            axis_lock_rule="Zero pitch and roll." if x else "Zero yaw and roll.")
        notes = "请附上 refs/head_crop.png。"
        if key in parents:
            notes += "可依次附上正交参考图 " + "、".join(f"nine_{k}.png" for k in parents[key]) + "。"
        entries.append(dict(key=key, label=label, parents=["c", *parents.get(key, [])],
                            expected_filename=f"nine_{key}.png", ref_key="head_crop", aspect_ratio="1:1",
                            recommended_size=ops.choose_api_image_size(box[2]), prompt=prompt, notes=notes))
    return entries


def _markdown(items, refs, nine):
    lines = ["# NB3 / Google Flow 图层提示词", ""]
    for item in items:
        lines.extend([f"## {item['group'] or '其他'} / {item['name']} ({item['id']})", "",
                      f"参考图 `{refs[item['ref_key']]}` → `{item['expected_filename']}` "
                      f"（{item['aspect_ratio']}，{item['recommended_size']}）", "", item["notes"], ""])
        for label, field in (("纯色背景", "prompt_chroma"), ("原生透明", "prompt_transparent")):
            lines.extend([f"### {label}", "", "~~~text", item[field].strip(), "~~~", ""])
    lines.extend(["## 九向头部参考（3×3）", ""])
    for item in nine:
        lines.extend([f"### {item['label']} → `{item['expected_filename']}`", "", item["notes"], "",
                      "~~~text", item["prompt"].strip(), "~~~", ""])
    return "\n".join(lines)


def export_prompt_pack(image_path, plan: SplitPlan, work_dir, *, layer_ids=None, chroma_key_hex=None) -> dict:
    selected = None if layer_ids is None else set(layer_ids)
    parts = plan.layers_front_to_back
    if selected is not None and (not selected or selected - {p.id for p in parts}):
        raise ValueError("empty or unknown layer IDs")
    key = _key(plan, chroma_key_hex)
    source = _read(image_path)
    h, w = source.shape[:2]
    root = Path(work_dir)
    pack = root / "prompt_pack"
    (pack / "refs").mkdir(parents=True, exist_ok=True)
    hair = [root / "layers" / f"{p.id}.png" for p in parts
            if p.role == "hair_front" or p.id in ("001_hat", "002_hairpins", "003_ahoge")]
    hair = [path for path in hair if path.is_file()]
    refs = {}

    def save(name, pixels):
        refs[name] = f"refs/{name}.png"
        with _atomic(pack / refs[name]) as temp:
            temp.write_bytes(_png(pixels))

    fill = ImageColor.getcolor(key, "RGBA")
    full = _on_background(source, fill)
    save("full_body", full)
    for name in _CROPS:
        box = ops.compute_crop_box(getattr(plan.recommended_crops, name), w, h)
        save(name, ops.extract_square_crop(full, box, fill))
    if hair:
        rear = next((p for p in parts if p.role == "hair_back" or p.id == "057_hair_back"), None)
        if rear:
            pixels, _, _, _ = _request_parts(rear, plan.model_copy(update={"chroma_key_hex": key}),
                                             source, hair, _TEMPLATES, False, True)
        else:
            pixels = ops.build_rear_hair_reference(full, map(_read, hair), fill)
        save("rear_hair_ref", pixels)
    entries = build_prompt_entries(plan, w, h, rear_hair_ref_available=bool(hair), chroma_key_hex=key)
    items = [item for item in entries if selected is None or item["id"] in selected]
    nine = build_nine_view_entries(plan, w, h, chroma_key_hex=key)
    data = dict(nine_view=dict(angle_x=30, angle_y=20, ref_key="head_crop", items=nine),
                schema_version="1.0", canvas_width=w, canvas_height=h, chroma_key_hex=key,
                references=refs, items=items, zip_path="prompt_pack/prompt_pack.zip")
    write_json(pack / "prompt_pack.json", data)
    (pack / "prompts.md").write_text(_markdown(items, refs, nine), encoding="utf-8", newline="\n")
    with _atomic(root / data["zip_path"]) as temp:
        with ZipFile(temp, "w") as archive:
            archive.writestr("README.txt", "打开 prompts.md，上传对应参考图并复制一种提示词。"
                             "按目标文件名保存结果，图层用 import-layer、九向参考用 import-nine-view 导入。\n")
            for name in ("prompts.md", "prompt_pack.json", *refs.values()):
                archive.write(pack / name, name)
    return data


def match_part_id(filename: str, plan: SplitPlan) -> str:
    stem = Path(filename).stem.casefold()
    matches = []
    for part in plan.layers_front_to_back:
        key = part.id.casefold()
        if stem == key:
            return part.id
        if re.search(r"(?:^|[_ .-])" + re.escape(key) + r"(?=$|[_ .-])", stem):
            matches.append(part.id)
    if not matches:
        raise ValueError("No matching layer ID; specify --part-id")
    longest = max(map(len, matches))
    winners = [key for key in matches if len(key) == longest]
    if len(winners) != 1:
        raise ValueError(f"Ambiguous layer IDs {winners}; specify --part-id")
    return winners[0]


def _decode(data):
    formats = ("PNG", "JPEG", "WEBP")
    try:
        with Image.open(BytesIO(data), formats=formats) as image:
            if image.width * image.height > 64_000_000:
                raise ValueError("Image exceeds 64 million pixels")
            image.verify()
        with Image.open(BytesIO(data), formats=formats) as image:
            return image.convert("RGBA")
    except Image.DecompressionBombError as exc:
        raise ValueError("Image exceeds 64 million pixels") from exc
    except (OSError, SyntaxError) as exc:
        raise ValueError("Invalid PNG, JPEG or WEBP image") from exc


def _apply_matte(rgba, blend, mode, key):
    if mode == "raw":
        return rgba, mode
    alpha = np.mean(rgba[..., 3] < 240) >= .01
    if blend not in ("multiply", "linear_dodge", "screen"):
        native = mode == "alpha" or (mode == "auto" and alpha)
        applied = "alpha" if native else "chroma"
    elif mode == "alpha" and alpha:
        return ops.clean_native_alpha(rgba, 16), "alpha"
    else:
        native = False
        applied = "white_bg_shadow" if blend == "multiply" else "black_bg_highlight"
    return _matte(rgba, blend, native, key), applied


def import_layer_image(image_bytes: bytes, source_image_path, plan: SplitPlan, work_dir, *,
                       part_id: str | None = None, filename: str | None = None,
                       matte_mode: str = "auto", placement: str = "auto",
                       chroma_key_hex: str | None = None) -> dict:
    part_id = part_id or match_part_id(filename or "", plan)
    parts = plan.layers_front_to_back
    part = next((p for p in parts if p.id == part_id), None)
    if part is None:
        raise ValueError("Unknown layer ID")
    if matte_mode not in ("auto", "raw", "chroma", "alpha"):
        raise ValueError("Invalid matte_mode")
    if placement not in ("auto", "crop", "canvas"):
        raise ValueError("Invalid placement")
    key = _key(plan, chroma_key_hex)
    image = _decode(image_bytes)
    with Image.open(source_image_path) as source:
        w, h = source.size
    box = _box(plan, part, w, h)
    if box is None:
        placement = "canvas"
    elif placement == "auto":
        ratio = image.width / image.height
        closer = abs(w / h - 1) > .15 and abs(ratio - w / h) < abs(ratio - 1)
        placement = "canvas" if image.size == (w, h) or closer else "crop"
    size = (box[2], box[2]) if placement == "crop" else (w, h)
    rgba = np.array(image.resize(size, Image.Resampling.LANCZOS))
    pixels, applied = _apply_matte(rgba, part.blend_mode, matte_mode, key)
    if placement == "crop":
        pixels = ops.paste_crop_to_canvas(pixels, box, w, h)

    root = Path(work_dir)
    filename = f"layers/{part_id}.png"
    (root / "layers").mkdir(parents=True, exist_ok=True)
    with _atomic(root / filename) as temp:
        temp.write_bytes(_png(pixels))
    status = _finish_import(root, plan, source_image_path, w, h, [part_id], "manual")
    return dict(part_id=part_id, name=part.name, layer_path=filename,
                placement=placement, matte_applied=applied, **status)


def _finish_import(root, plan, source_image_path, w, h, imported, backend):
    from .seethrough_adapter import _fine_files, _write_fine_manifest

    files = _fine_files(root, plan)
    hybrid = _write_fine_manifest(root, plan, source_image_path, w, h, files)
    report_path = root / "split_report.json"
    manifest_path = root / "manifest.json"
    report = json.loads(report_path.read_bytes()) if report_path.exists() else {}
    if hybrid:
        report["backend"] = "hybrid"
    elif not report.get("backend") or report["backend"] == "seethrough":
        report["backend"] = backend
    report["plan_path"] = str(root / "plan.json")
    report["manifest_path"] = str(manifest_path)
    report.setdefault("skipped_cached_layers", [])
    report["generated_layers"] = list(dict.fromkeys([*report.get("generated_layers", []), *imported]))
    for part_id in imported:
        report.setdefault("failed_layers", {}).pop(part_id, None)
    write_json(report_path, report)
    return dict(hybrid_merged=hybrid, ready_count=len(files),
                total_count=len(plan.layers_front_to_back), manifest_path=str(manifest_path))


def match_nine_view_key(filename: str) -> str:
    stem = Path(filename).stem.lower()
    if stem in ("nine_view_sheet", "nine_sheet", "sheet") or "3x3" in stem:
        return "sheet"
    keys = set(re.split("[^a-z0-9]+", stem)).intersection(("c", *_DIRECTIONS))
    if len(keys) != 1:
        raise ValueError("无法唯一识别九向方向，请指定方向或使用 nine_ul.png 等文件名")
    return keys.pop()


def import_nine_view_image(image_bytes: bytes, source_image_path, plan: SplitPlan, work_dir, *,
                           view_key: str = "auto", filename: str | None = None, cell_size: int = 512,
                           chroma_key_hex: str | None = None) -> dict:
    if not view_key or view_key == "auto":
        view_key = match_nine_view_key(filename or "")
    if view_key not in ("sheet", "c", *_DIRECTIONS) or cell_size < 64:
        raise ValueError("无效的九向方向或单格尺寸")
    image = _decode(image_bytes)
    fill = ImageColor.getcolor(_key(plan, chroma_key_hex), "RGBA")
    root = Path(work_dir)
    report_path = root / "split_report.json"
    report = json.loads(report_path.read_bytes()) if report_path.exists() else SplitRunReport(
        backend="manual", plan_path=str(root / "plan.json"), manifest_path=str(root / "manifest.json"),
        generated_layers=[], skipped_cached_layers=[], failed_layers={}).model_dump()
    with Image.open(source_image_path) as source:
        box = ops.compute_crop_box(plan.recommended_crops.head_crop, *source.size)
    size = (box[2], box[2])
    folder = root / "nine_view"
    folder.mkdir(parents=True, exist_ok=True)
    paths = {k: folder / f"{k}.png" for k in ("c", *_DIRECTIONS)}
    sheet = folder / "nine_view_sheet.png"
    if view_key != "c" and not paths["c"].exists():
        center = ops.extract_square_crop(_on_background(_read(source_image_path), fill), box, fill)
        with _atomic(paths["c"]) as temp:
            temp.write_bytes(_png(center))
    saved = sheet
    if view_key != "sheet":
        saved = paths[view_key]
        with _atomic(saved) as temp:
            image.resize(size, Image.Resampling.LANCZOS).save(temp, "PNG")
        blank = Image.new("RGBA", size)
        tiles = {k: _read(path) if path.is_file() else blank for k, path in paths.items()}
        image = ops.stitch_nine_view_sheet(tiles, cell_size)
    with _atomic(sheet) as temp:
        image.save(temp, "PNG")
    views = {k: str(path) for k, path in paths.items() if path.is_file()}
    report["nine_view"] = NineViewReport(angle_x=30, angle_y=20, center_path=views["c"],
                                         views=views, sheet_path=str(sheet)).model_dump()
    write_json(report_path, report)
    missing = [k for k in _DIRECTIONS if k not in views]
    return dict(view_key=view_key, saved_path=saved.relative_to(root).as_posix(),
                sheet_path=sheet.relative_to(root).as_posix(), completed_views=list(views),
                missing_views=missing, complete=view_key == "sheet" or not missing)
