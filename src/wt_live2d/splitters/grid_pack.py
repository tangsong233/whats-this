"""Batch NB3 parts into uniform sprite sheets for manual or API generation."""
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageColor

from ..schema.split import SplitPlan, SplitRunReport
from . import image_ops as ops
from .base import load_mit_presets, write_json
from .gemini_client import FatalGenerationError
from .nb3_splitter import IMAGE_MODEL, _Cache, _hash, _on_background, _png, _read, build_ref8_anatomy_cues
from .prompt_pack import _apply_matte, _atomic, _box, _decode, _finish_import, _key, build_nine_view_entries

_CROPS = {"face_zoom": ("脸部特写", 9), "head_crop": ("头部", 6), "upper_crop": ("上身", 6),
          "lower_crop": ("下身", 6), "full_body": ("全身", 4)}
_BLENDS = {"normal": "常规", "multiply": "正片叠底", "linear_dodge": "线性减淡",
           "screen": "滤色", "overlay": "叠加"}
_ESSENTIAL = set("""
005_bangs_center 006_side_hair_l 007_side_hair_r 057_hair_back
009_brow_l 010_brow_r 013_lash_upper_l 014_lash_upper_r 017_eye_hl_l 018_eye_hl_r
021_iris_l 022_iris_r 023_sclera_l 024_sclera_r 026_mouth_upper_lip 027_mouth_lower_lip
031_mouth_cavity 033_face_base 042_neck 043_arm_l_upper 044_arm_r_upper 047_torso_chest
055_leg_l 056_leg_r
""".split())


def select_grid_parts(plan: SplitPlan, *, preset="core_face", layer_ids=None):
    parts = plan.layers_front_to_back
    if layer_ids is not None:
        ids = set(layer_ids)
        if not ids or ids - {p.id for p in parts}:
            raise ValueError("empty or unknown layer IDs")
        return [p for p in parts if p.id in ids]
    if preset == "full":
        return list(parts)
    if preset == "core_face":
        pattern = r"brow|eyelash|eye|pupil|iris|sclera|mouth|lip|teeth|tongue|blush|nose"
        return [p for p in parts if p.role in ("eye", "mouth") or re.search(pattern, p.id, re.I)]
    if preset != "essential":
        raise ValueError("Unknown grid preset")
    selected = [p for p in parts if p.id in _ESSENTIAL]
    if selected:
        return selected
    quotas = dict(eye=8, mouth=3, face=1, hair_front=3, hair_back=1, body=6, highlight=2)
    for part in parts:
        if quotas.get(part.role, 0) and not part.is_expression_alt:
            selected.append(part)
            quotas[part.role] -= 1
    return selected or parts[:1]


def _instructions(rows, cols, bg):
    return (f"Generate one strictly aligned {rows}×{cols} grid ({rows} rows, {cols} columns) "
            f"of equal cells covering the entire image. Use a uniform solid {bg} background. "
            "No grid lines, borders, gutters, labels, text or watermarks. In each cell keep the "
            "reference framing, scale, position, colors and style. Never center or enlarge a part. "
            "Coordinates and IDs are instructions only.")


def build_grid_sheets(plan: SplitPlan, canvas_width: int, canvas_height: int, *,
                      preset="core_face", layer_ids=None, chroma_key_hex=None) -> list[dict]:
    key = _key(plan, chroma_key_hex)
    groups = {}
    for part in select_grid_parts(plan, preset=preset, layer_ids=layer_ids):
        groups.setdefault((part.crop_source, part.blend_mode), []).append(part)
    sheets = []
    for (crop, blend), parts in groups.items():
        label, capacity = _CROPS[crop]
        bg = {"multiply": "#FFFFFF", "linear_dodge": "#000000", "screen": "#000000"}.get(blend, key)
        box = _box(plan, parts[0], canvas_width, canvas_height)
        for start in range(0, len(parts), capacity):
            chunk = parts[start:start + capacity]
            n = len(chunk)
            rows, cols = next((r, c) for r, c in [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3)] if r * c >= n)
            sheet_id = f"grid_{len(sheets)+1:02d}_{crop}_{blend}"
            lines = [_instructions(rows, cols, bg), "Isolate ONLY the specified part per cell."]
            cells = []
            for i in range(rows * cols):
                row, col = divmod(i, cols)
                pos = f"Row {row+1}, Col {col+1}"
                if i >= n:
                    lines.append(f"{pos}: Leave empty, solid {bg} only.")
                    continue
                p = chunk[i]
                cells.append(dict(index=i, row=row, col=col, id=p.id, name=p.name, role=p.role))
                lines.append(f"{pos} [{p.id}]: {p.part_task} {p.inpaint_instruction}".rstrip())
            sheets.append(dict(
                sheet_id=sheet_id, title=f"{label} · {_BLENDS[blend]} {rows}×{cols} ({n} 层)",
                rows=rows, cols=cols, crop_source=crop, ref_key=crop, blend_mode=blend,
                box=list(box) if box else None, aspect_ratio="1:1" if rows == cols else f"{cols}:{rows}",
                recommended_size="4K" if rows * cols >= 6 else "2K",
                expected_filename=f"{sheet_id}.png", cells=cells, prompt="\n".join(lines),
                notes=f"附上 refs/{crop}.png，整张保存为 {sheet_id}.png，勿裁边或添加分隔线。"))
    return sheets


def _nine_view(plan, w, h, key):
    views = build_nine_view_entries(plan, w, h, chroma_key_hex=key)
    directions = {d["key"]: d for d in load_mit_presets()["ref8_directions"]}
    cues = {v["key"]: build_ref8_anatomy_cues(directions[v["key"]], 30, 20) for v in views}
    cues["c"] = "Front view, unchanged."
    lines = [_instructions(3, 3, key), "Show the same complete head with zero roll in all nine views."]
    for i, direction in enumerate("ul u ur l c r dl d dr".split()):
        lines.append(f"Row {i//3+1}, Col {i%3+1} [{direction}]: {cues[direction]}")
    return dict(ref_key=views[0]["ref_key"], prompt="\n".join(lines), aspect_ratio="1:1",
                recommended_size="4K", expected_filename="nine_sheet.png")


def export_grid_pack(image_path, plan: SplitPlan, work_dir, *, preset="core_face",
                     layer_ids=None, chroma_key_hex=None) -> dict:
    key = _key(plan, chroma_key_hex)
    source = _read(image_path)
    h, w = source.shape[:2]
    sheets = build_grid_sheets(plan, w, h, preset=preset, layer_ids=layer_ids, chroma_key_hex=key)
    if not sheets:
        raise ValueError("No layers match grid preset")
    pack = Path(work_dir) / "grid_pack"
    (pack / "refs").mkdir(parents=True, exist_ok=True)
    fill = ImageColor.getcolor(key, "RGBA")
    full = _on_background(source, fill)
    nine = _nine_view(plan, w, h, key)
    refs = {}
    for name in dict.fromkeys(item["ref_key"] for item in [*sheets, nine]):
        pixels = full
        if name != "full_body":
            box = ops.compute_crop_box(getattr(plan.recommended_crops, name), w, h)
            pixels = ops.extract_square_crop(full, box, fill)
        refs[name] = f"refs/{name}.png"
        with _atomic(pack / refs[name]) as temp:
            temp.write_bytes(_png(pixels))
    data = dict(schema_version="1.0", preset=preset, canvas_width=w, canvas_height=h,
                chroma_key_hex=key, references=refs, sheets=sheets, nine_view_sheet_prompt=nine,
                zip_path="grid_pack/grid_pack.zip")
    write_json(pack / "grid_pack.json", data)
    sections = ["# 拼盘提示词"]
    for item in [*sheets, nine]:
        sections.append(f"## {item.get('title', '九向头转')} · {item['aspect_ratio']} · {item['recommended_size']}\n\n"
                        + item.get("notes", "附上 refs/head_crop.png，保存为 nine_sheet.png。")
                        + "\n\n" + item["prompt"])
    with _atomic(pack / "grid_prompts.md") as temp:
        temp.write_bytes(("\n\n".join(sections) + "\n").encode())
    with _atomic(pack / "grid_pack.zip") as temp, ZipFile(temp, "w") as archive:
        archive.writestr("README.txt", "按 grid_prompts.md 逐张生成并按指定文件名保存。拼盘用 import-grid，九向图用 import-nine-view --view sheet。\n")
        for filename in ["grid_prompts.md", "grid_pack.json", *refs.values()]:
            archive.write(pack / filename, filename)
    return data


class _NoSheetMatch(ValueError):
    pass


def match_grid_sheet_id(filename: str, sheets: list[dict]) -> str:
    name = Path(filename).name.casefold()
    matches = [s["sheet_id"] for s in sheets
               if re.search(r"(?<![^\W_])" + re.escape(s["sheet_id"].casefold()) + r"(?![^\W_])", name)]
    if not matches:
        raise _NoSheetMatch("Unknown grid sheet filename")
    if len(matches) > 1:
        raise ValueError("Ambiguous grid sheet filename")
    return matches[0]


def _find_sheet(root, plan, w, h, sheet_id, filename, preset, layer_ids, key):
    path = root / "grid_pack/grid_pack.json"
    for saved in (True, False):
        if saved:
            if not path.is_file():
                continue
            pack = json.loads(path.read_bytes())
            sheets = pack["sheets"]
        else:
            sheets = build_grid_sheets(plan, w, h, preset=preset, layer_ids=layer_ids, chroma_key_hex=key)
        try:
            target = sheet_id or match_grid_sheet_id(filename or "", sheets)
        except _NoSheetMatch:
            if saved:
                continue
            raise
        for sheet in sheets:
            if sheet["sheet_id"].casefold() != target.casefold():
                continue
            if saved:
                if (pack["canvas_width"], pack["canvas_height"]) != (w, h):
                    raise ValueError("Grid canvas dimensions differ")
                if key is None:
                    key = pack["chroma_key_hex"]
            return sheet, _key(plan, key)
    raise ValueError("Unknown grid sheet ID")


def import_grid_sheet_image(image_bytes: bytes, source_image_path, plan: SplitPlan, work_dir, *,
                            sheet_id=None, filename=None, preset="core_face", layer_ids=None,
                            matte_mode="auto", margin_ratio=0.015, chroma_key_hex=None) -> dict:
    if not 0 <= margin_ratio <= .1:
        raise ValueError("Invalid margin_ratio")
    if matte_mode not in ("auto", "chroma", "alpha", "raw"):
        raise ValueError("Invalid matte_mode")
    root = Path(work_dir)
    with Image.open(source_image_path) as source:
        w, h = source.size
    sheet, key = _find_sheet(root, plan, w, h, sheet_id, filename, preset, layer_ids, chroma_key_hex)
    ids = [c["id"] for c in sheet["cells"]]
    parts = select_grid_parts(plan, layer_ids=ids)
    rows, cols = sheet["rows"], sheet["cols"]
    box = _box(plan, parts[0], w, h)
    if ([p.id for p in parts] != ids or sheet["box"] != (list(box) if box else None)
            or any(p.crop_source != sheet["crop_source"] or p.blend_mode != sheet["blend_mode"]
                   for p in parts) or not 1 <= rows <= 3 or not 1 <= cols <= 3 or len(ids) > rows * cols):
        raise ValueError("Grid sheet does not match plan")
    for i, cell in enumerate(sheet["cells"]):
        if cell["index"] != i or (cell["row"], cell["col"]) != divmod(i, cols):
            raise ValueError("Invalid grid cell coordinates")
    image = _decode(image_bytes)
    if image.width < cols or image.height < rows:
        raise ValueError("Image too small for grid")
    size = (box[2], box[2]) if box else (w, h)
    (root / "layers").mkdir(parents=True, exist_ok=True)
    applied = {}
    for i, part in enumerate(parts):
        row, col = divmod(i, cols)
        x, right = col * image.width // cols, (col + 1) * image.width // cols
        y, bottom = row * image.height // rows, (row + 1) * image.height // rows
        dx, dy = round((right - x) * margin_ratio), round((bottom - y) * margin_ratio)
        tile = image.crop((x + dx, y + dy, right - dx, bottom - dy))
        rgba = np.array(tile.resize(size, Image.Resampling.LANCZOS))
        pixels, applied[part.id] = _apply_matte(rgba, part.blend_mode, matte_mode, key)
        if box:
            pixels = ops.paste_crop_to_canvas(pixels, box, w, h)
        with _atomic(root / "layers" / f"{part.id}.png") as temp:
            temp.write_bytes(_png(pixels))
    status = _finish_import(root, plan, source_image_path, w, h, ids, "grid")
    return dict(sheet_id=sheet["sheet_id"], title=sheet["title"], imported_layers=ids,
                matte_applied=applied, **status)


def run_nb3_grid_split(client, image_path, plan: SplitPlan, work_dir, *, preset="core_face",
                       layer_ids=None, image_model=IMAGE_MODEL, force=False, chroma_key_hex=None,
                       strict_fail=False) -> SplitRunReport:
    root = Path(work_dir)
    data = export_grid_pack(image_path, plan, root, preset=preset, layer_ids=layer_ids,
                            chroma_key_hex=chroma_key_hex)
    pack = root / "grid_pack"
    (pack / "generated").mkdir(exist_ok=True)
    cache = _Cache(pack / "grid_cache.json")
    write_json(root / "plan.json", plan.model_dump())
    report = SplitRunReport(backend="nb3-grid", plan_path=str(root / "plan.json"),
                            manifest_path=str(root / "manifest.json"), generated_layers=[],
                            skipped_cached_layers=[], failed_layers={})
    for sheet in data["sheets"]:
        sid = sheet["sheet_id"]
        output = pack / "generated" / sheet["expected_filename"]
        ref = (pack / data["references"][sheet["ref_key"]]).read_bytes()
        options = dict(aspect_ratio=sheet["aspect_ratio"], image_size=sheet["recommended_size"],
                       transparent=False)
        params = dict(model=image_model, prompt_hash=_hash(sheet["prompt"].encode()),
                      ref_hash=_hash(ref), **options)
        try:
            hit = not force and cache.hit(sid, params, output)
            if not hit:
                result = client.generate_image(image_model, sheet["prompt"], [ref], **options)
                image = _decode(result)
                if image.width < sheet["cols"] or image.height < sheet["rows"]:
                    raise ValueError("Image too small for grid")
                cache.save(sid, params, output, np.asarray(image))
            status = import_grid_sheet_image(output.read_bytes(), image_path, plan, root, sheet_id=sid)
            if status["hybrid_merged"]:
                report.backend = "hybrid"
            dest = report.skipped_cached_layers if hit else report.generated_layers
            dest.extend(status["imported_layers"])
        except Exception as exc:
            report.failed_layers.update({c["id"]: str(exc) for c in sheet["cells"]})
            if strict_fail or isinstance(exc, FatalGenerationError):
                break
    write_json(root / "split_report.json", report.model_dump())
    if not (report.generated_layers or report.skipped_cached_layers) or (strict_fail and report.failed_layers):
        raise RuntimeError(f"NB3 grid split failed: {report.failed_layers}")
    return report
