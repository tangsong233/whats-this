"""Assemble a self-contained VTube Studio export without changing its inputs."""

import json
from collections.abc import Sequence
from numbers import Integral
import shutil
import uuid
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory, TemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from PIL import Image

from ..schema.rig import ExportTargetReport
from .export_checks import (
    _member, _object, artifact_errors, inspect_moc3_runtime_warnings,
)
from .moc3_inspector import _bleed_stats, parse_moc3


def _fill_rgb(out, seeds, clear):
    distances, labels = cv2.distanceTransformWithLabels(
        (~seeds).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    del distances
    # Each seed has a distinct label. Only write pixels with exactly zero alpha.
    palette = np.empty((int(labels.max()) + 1, 3), dtype=np.uint8)
    palette[labels[seeds]] = out[:, :, :3][seeds]
    out[:, :, :3][clear] = palette[labels[clear]]


def dilate_transparent_rgb(rgba: np.ndarray) -> tuple[np.ndarray, dict]:
    if rgba.ndim != 3 or rgba.shape[2] != 4 or not rgba.size or rgba.dtype != np.uint8:
        raise ValueError("Expected nonempty uint8 RGBA image")
    out = rgba.copy()
    alpha = rgba[:, :, 3]
    before = _bleed_stats(rgba)
    if before["transparent_pixels"] and alpha.any():
        seeds = alpha >= (16 if alpha.max() >= 16 else 1)
        clear = alpha == 0
        _fill_rgb(out, seeds, clear)
        # Pure black seeds leave black gaps. Limit the second pass to these gaps
        # and never invent a colour for an entirely black drawing.
        black = cv2.inRange(out, (0, 0, 0, 0), (0, 0, 0, 255)) != 0
        gaps = clear & black
        if gaps.any():
            coloured = seeds & ~black
            if not coloured.any():
                coloured = (alpha > 0) & ~black
            if coloured.any():
                _fill_rgb(out, coloured, gaps)
    return out, {"before": before, "after": _bleed_stats(out)}


# Input endpoints paired with the desired output endpoints before rig limits.
_FACE = [
    ("FacePositionZ", "BodyLeanZ", 10, -10, -10, 10),
    ("EyeOpenLeft", "EyeLOpen", 0, 1, 0, 1),
    ("EyeOpenRight", "EyeROpen", 0, 1, 0, 1),
    ("EyeLeftX", "EyeBallX", -1, 1, -1, 1),
    ("EyeLeftY", "EyeBallY", -1, 1, -1, 1),
    ("MouthOpen", "MouthOpenY", 0, 1, 0, 1),
    ("MouthSmile", "MouthForm", 0, 1, -1, 1),
    ("Brows", "BrowLY", 0, 1, -1, 1),
    ("Brows", "BrowRY", 0, 1, -1, 1),
] + [
    ("FaceAngle" + axis, prefix + axis, -30, 30, -limit, limit)
    for axis in "XYZ" for prefix, limit in (("Angle", 30), ("BodyAngle", 10))
]
_MOUSE = [
    ("MousePosition" + axis, output, -1, 1, -limit, limit)
    for axis, output, limit in (
        ("X", "AngleX", 30), ("Y", "AngleY", 30), ("X", "AngleZ", -10),
        ("X", "BodyAngleX", 10), ("Y", "BodyAngleY", 10), ("X", "BodyAngleZ", -5),
        ("X", "EyeBallX", 1), ("Y", "EyeBallY", 1), ("Y", "BrowLY", 1), ("Y", "BrowRY", 1),
    )
]


def _guid(key):
    return uuid.uuid5(uuid.NAMESPACE_URL, key).hex


def build_vtube_config(moc_info: dict, model3_filename: str, model_name: str, *,
                       mode: str = "face", expression_files=(), icon_filename: str = "") -> dict:
    if mode not in ("face", "mouse"):
        raise ValueError(f"Invalid VTS mode: {mode}")
    model_id = _guid(f"vts/{model_name}/{model3_filename}")
    params = {row["id"]: row for row in moc_info["parameters"]}
    bindings = []
    for source, suffix, start, end, lower, upper in (_FACE if mode == "face" else _MOUSE):
        target = "Param" + suffix
        if target not in params:
            continue
        low, high = params[target]["min"], params[target]["max"]
        bindings.append(dict(
            Input=source, Output=target, InputRangeLower=start, InputRangeUpper=end,
            OutputRangeLower=max(low, min(high, lower)), OutputRangeUpper=max(low, min(high, upper)),
            UseBlinking=target in ("ParamEyeLOpen", "ParamEyeROpen"), UseBreathing=False,
        ))
    auto = ["ParamBreath"]
    if mode == "mouse":
        auto.extend(("ParamEyeLOpen", "ParamEyeROpen"))
    for target in auto:
        if target in params:
            bindings.append(dict(Input="", Output=target, InputRangeLower=0, InputRangeUpper=1,
                                 OutputRangeLower=params[target]["min"], OutputRangeUpper=params[target]["max"],
                                 UseBlinking=target != "ParamBreath", UseBreathing=target == "ParamBreath"))
    canvas = moc_info["canvas"]
    width, height = canvas["width"], canvas["height"]
    scale = 2 * canvas.get("ppu", width) / max(width, height)
    position = dict(Scale=scale, PositionX=(canvas.get("origin_x", width / 2) / width - .5) * scale,
                    PositionY=(.5 - canvas.get("origin_y", height / 2) / height) * scale)
    hotkeys = [
        dict(HotkeyID=_guid(f"{model_id}/{file}"), Name=Path(file).name.removesuffix(".exp3.json"),
             Action="ToggleExpression", File=file)
        for file in sorted(set(expression_files), key=lambda f: (Path(f).name, f))
    ]
    return dict(ModelName=model_name, ModelID=model_id,
                FileReferences=dict(Model=model3_filename, Icon=icon_filename),
                ModelPosition=position, ModelPositionMovement=dict(X=0, Y=0, Z=0),
                Live2DPhysicsFPS=3, UseLegacyPhysics=False, ParameterSettings=bindings,
                Hotkeys=hotkeys)


def _valid_box(size, box):
    if (not isinstance(box, Sequence) or isinstance(box, (bytes, bytearray))
            or len(box) != 4 or any(isinstance(n, bool) or not isinstance(n, Integral) for n in box)):
        return None
    x0, y0, x1, y1 = map(int, box)
    if 0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]:
        return x0, y0, x1, y1
    return None


def resolve_face_box(reference_image, face_box):
    if reference_image is None or face_box is None:
        return None
    try:
        if isinstance(reference_image, Image.Image):
            return _valid_box(reference_image.size, face_box)
        with Image.open(reference_image) as image:
            return _valid_box(image.size, face_box)
    except (OSError, TypeError, ValueError, AttributeError, OverflowError, Image.DecompressionBombError):
        return None


def _icon(source, box, destination):
    with Image.open(source) as image:
        image = image.convert("RGBA")
    if box is not None:
        valid = _valid_box(image.size, box)
        if valid is None:
            raise ValueError("Invalid face_box")
        x0, y0, x1, y1 = valid
        side = max(x1 - x0, y1 - y0) * 1.5
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    else:
        x0, y0, x1, y1 = image.getbbox() or (0, 0, image.width, image.height)
        side = min(min(x1 - x0, y1 - y0) * 1.05, image.width, image.height)
        cx, cy = (x0 + x1) / 2, y0 + side / 2
    left, top = round(cx - side / 2), round(cy - side / 2)
    size = max(1, round(side))
    if box is None:
        left = max(0, min(left, image.width - size))
        top = max(0, min(top, image.height - size))
    image.crop((left, top, left + size, top + size)).resize((512, 512), Image.Resampling.LANCZOS).save(destination)


def _export(path):
    return ExportTargetReport(target="moc3", output_path=str(path))


def _validate(entry):
    refs = _object(entry).get("FileReferences")
    if not isinstance(refs, dict):
        raise ValueError("Invalid FileReferences")
    moc = _member(entry.parent, refs.get("Moc"))
    export = _export(moc)
    errors = artifact_errors(export, model_entry=entry)
    if errors:
        raise ValueError("; ".join(errors))
    info = parse_moc3(moc)
    if info["errors"] or info["is_placeholder"]:
        raise ValueError("; ".join(info["errors"]) or "Placeholder moc3 has no runtime data")
    return refs, info, export


def _dependencies(refs):
    for key in ("Moc", "Physics", "DisplayInfo", "Pose", "UserData"):
        if key in refs:
            yield refs[key]
    yield from refs["Textures"]
    for group in [refs.get("Expressions", []), *refs.get("Motions", {}).values()]:
        for item in group:
            yield item["File"]
            if item.get("Sound"):
                yield item["Sound"]


def _copy_runtime(entry, refs, folder):
    root = entry.parent
    for member in dict.fromkeys([entry.name, *_dependencies(refs)]):
        path = _member(root, member)
        relative = path.relative_to(root)
        if ("_qa" in (part.lower() for part in relative.parts)
                or path.name.lower().endswith((".bak", ".report.json", ".vtube.json"))
                or relative != Path(member)):
            raise ValueError(f"Unsafe runtime member: {member}")
        dest = folder / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def _bleed(path):
    with Image.open(path) as image:
        out, stats = dilate_transparent_rgb(np.asarray(image.convert("RGBA")))
    Image.fromarray(out).save(path, format="PNG")
    return stats


def validate_model_name(name):
    if (not isinstance(name, str) or not name.strip() or name.startswith(".")
            or any(ord(c) < 32 for c in name) or name.strip(" .") != name or PureWindowsPath(name).name != name
            or PureWindowsPath(name).is_reserved() or any(c in name for c in '<>:"|?*')
            or name.lower() in ("_presets", "_qa", "_vts_build_report.json")):
        raise ValueError("Invalid model name")


def package_vts_bundle(moc_dir, out_dir, *, model_name=None, mode="face", reference_image=None,
                       face_box=None, bleed_textures=True, pack_zip=False) -> dict:
    root, out = Path(moc_dir).resolve(), Path(out_dir).resolve()
    if out.is_relative_to(root):
        raise ValueError("Output cannot be inside source")
    entries = list(root.glob("*.model3.json"))
    if len(entries) != 1:
        raise ValueError("Expected one .model3.json in source")
    entry = _member(root, entries[0].name)
    if entry != entries[0]:
        raise ValueError("Linked model entries are not supported")
    name = entry.name.removesuffix(".model3.json") if model_name is None else model_name
    validate_model_name(name)
    refs, info, _ = _validate(entry)
    expressions = [item["File"] for item in refs.get("Expressions", [])]
    icon = "icon.png" if reference_image is not None or face_box is not None else ""
    archive = name + "_VTS_share.zip"
    report_file = "_vts_build_report.json"
    if mode not in ("face", "mouse"):
        raise ValueError(f"Invalid VTS mode: {mode}")
    out.mkdir(parents=True, exist_ok=True)
    # Publish only a finished tree. Never merge stale configs or delete an existing bundle.
    targets = [name, "_presets", report_file] + ([archive] if pack_zip else [])
    if any((out / item).exists() or (out / item).is_symlink() for item in targets):
        raise ValueError("Bundle output already exists, choose a fresh output directory")
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        folder, presets = stage / name, stage / "_presets"
        presets.mkdir()
        _copy_runtime(entry, refs, folder)
        textures = {}
        if bleed_textures:
            for member in dict.fromkeys(refs["Textures"]):
                textures[member] = _bleed(_member(folder, member))
        if icon:
            if (folder / icon).exists():
                raise ValueError("icon.png conflicts with runtime dependency")
            source = reference_image if reference_image is not None else folder / refs["Textures"][0]
            _icon(source, face_box, folder / icon)
        for preset in ("face", "mouse"):
            config = build_vtube_config(info, entry.name, name, mode=preset,
                                        expression_files=expressions, icon_filename=icon)
            _write(presets / f"{name}.{preset}.vtube.json", config)
            if preset == mode:
                _write(folder / f"{name}.vtube.json", config)
        _, verified, export = _validate(folder / entry.name)
        warnings = inspect_moc3_runtime_warnings(export, export_root=folder)
        files = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())
        if pack_zip:
            with ZipFile(stage / archive, "w", compression=ZIP_DEFLATED) as bundle:
                for file in files:
                    bundle.write(stage / file, file)
            with ZipFile(stage / archive) as bundle:
                bad = bundle.testzip()
                if bad is not None:
                    raise ValueError(f"ZIP CRC failure: {bad}")
        report = dict(model_dir=str(out / name), model_name=name, mode=mode, files=files,
                      textures=textures, counts=verified["counts"], artifact_errors=[],
                      warnings=warnings, zip_path=str(out / archive) if pack_zip else None,
                      zip_crc_ok=True if pack_zip else None)
        _write(stage / report_file, report)
        published = []
        try:
            for item in targets:
                (stage / item).rename(out / item)
                published.append(item)
        except OSError:
            for item in reversed(published):
                (out / item).rename(stage / item)
            raise
    return report


def _remove_previous(old):
    # rmtree can fail after deleting some members (e.g. an open ZIP on Windows).
    # Keep an uncompressed, delete-on-close copy until removal has finished.
    with TemporaryFile(dir=old.parent, prefix=".vts_backup_") as backup:
        with ZipFile(backup, "w", strict_timestamps=False) as archive:
            for path in old.rglob("*"):
                if path.is_symlink() or path.is_junction():
                    raise ValueError("Linked bundle members are not supported")
                archive.write(path, path.relative_to(old).as_posix())
        try:
            shutil.rmtree(old)
        except BaseException:
            old.mkdir(exist_ok=True)
            with ZipFile(backup) as archive:
                for member in archive.namelist():
                    if not (old / member).exists():
                        archive.extract(member, old)
            raise


def package_vts_bundle_atomic_replace(moc_dir, out_dir, **kwargs):
    """Keep the current tree until the replacement and final report are ready."""
    dest = Path(out_dir)
    if dest.is_symlink() or dest.is_junction() or (dest.exists() and not dest.is_dir()):
        raise ValueError("Invalid bundle destination")
    dest, source = dest.resolve(), Path(moc_dir).resolve()
    if dest.is_relative_to(source) or source.is_relative_to(dest):
        raise ValueError("Source and output must be separate")
    stage = dest.with_name(".vts_stage_" + uuid.uuid4().hex)
    old = dest.with_name(".vts_old_" + uuid.uuid4().hex)
    stage.mkdir(parents=True)
    try:
        report = package_vts_bundle(source, stage, **kwargs)
        report["model_dir"] = str(dest / report["model_name"])
        if report["zip_path"]:
            report["zip_path"] = str(dest / Path(report["zip_path"]).name)
        _write(stage / "_vts_build_report.json", report)
        if dest.exists():
            dest.rename(old)
        try:
            stage.rename(dest)
            if old.exists():
                _remove_previous(old)
        except BaseException:
            if old.exists():
                if dest.exists():
                    dest.rename(stage)
                old.rename(dest)
            raise
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)
