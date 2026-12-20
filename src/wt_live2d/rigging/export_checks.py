"""Read-only verification of PSD2Live exports on the shared filesystem."""

import hashlib
import json
import math
import re
from pathlib import Path, PureWindowsPath

from PIL import Image

from .moc3_inspector import TABLE_END, inspect_texture_bleed, parse_moc3

from ..postprocess.psd_builder import staging_directory


def _object(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return data


def _member(folder, name):
    if not isinstance(name, str) or not name or PureWindowsPath(name).anchor or ":" in name:
        raise ValueError(f"Invalid export member: {name!r}")
    if ".." in PureWindowsPath(name).parts:
        raise ValueError(f"Outside export folder: {name}")
    path = (folder / name).resolve()
    if not path.is_relative_to(folder):
        raise ValueError(f"Outside export folder: {name}")
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty export member: {name}")
    return path


def _array(value, label):
    if not isinstance(value, list):
        raise ValueError(f"Invalid array: {label}")
    return value


def _motion_counts(curves, name, *, repair=False):
    """Count Cubism segments and points. Only fix small linear mouth resets."""
    segments = points = fixed = 0
    for curve in curves:
        if not isinstance(curve, dict) or not curve.get("Id"):
            raise ValueError(f"Invalid curve: {name}")
        seq = _array(curve.get("Segments"), "Segments")
        if len(seq) < 2 or not all(type(v) in (int, float) and math.isfinite(v) for v in seq):
            raise ValueError(f"Invalid samples: {name}")
        points += 1
        i = 2
        previous_kind = None
        while i < len(seq):
            kind = seq[i]
            end = i + (7 if kind == 1 else 3)
            if kind not in (0, 1, 2, 3) or end > len(seq):
                raise ValueError(f"Invalid segment: {name}")
            start, stop = seq[i - 2], seq[end - 2]
            if stop <= start:
                # PSD2Live can emit a near-closed mouth and a reset at the same
                # instant. Preserve both values and the instant of full closure.
                earlier = start - 0.00001
                if (repair and curve.get("Target") == "Parameter" and curve["Id"] == "ParamMouthOpenY"
                        and previous_kind == kind == 0 and stop == start and 0 <= start < 120
                        and 0 < seq[i - 1] <= 0.02 and seq[end - 1] == 0
                        and earlier - seq[i - 5] >= 0.001):
                    seq[i - 2] = earlier
                    fixed += 1
                else:
                    raise ValueError(f"Non-increasing key times: {name} / {curve['Id']} at {stop}")
            segments += 1
            points += 3 if kind == 1 else 1
            previous_kind = kind
            i = end
    return {"CurveCount": len(curves), "TotalSegmentCount": segments, "TotalPointCount": points}, fixed


def normalize_new_motions(report, previous):
    """Only touch newly written, declared motion files. Keep byte-exact originals."""
    folder = report.parent.resolve()
    data = _object(report)
    if data.get("target") != "moc3":
        return {}
    pending = {}
    for name in _array(data.get("files", []), "files"):
        if not isinstance(name, str) or not name.lower().endswith(".motion3.json"):
            continue
        path = _member(folder, name)
        if path.parent != folder or previous.get(path) == path.stat().st_mtime_ns:
            continue
        motion = _object(path)
        counts, fixed = _motion_counts(_array(motion.get("Curves"), "Curves"), name, repair=True)
        if not fixed:
            continue
        meta = motion.get("Meta")
        if not isinstance(meta, dict) or any(meta.get(k) != v for k, v in counts.items()):
            raise ValueError(f"Motion metadata mismatch: {name}")
        pending[path] = (motion, fixed)
    result = {}
    for path, (motion, fixed) in pending.items():
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        backup = folder / f"{path.name}.{digest}.bak"
        if backup.exists():
            if backup.is_symlink() or backup.read_bytes() != raw:
                raise ValueError(f"Unexpected backup: {backup.name}")
        else:
            with backup.open("xb") as stream:
                stream.write(raw)
        with staging_directory(folder) as stage:
            temp = stage / path.name
            temp.write_text(json.dumps(motion, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8", newline="\n")
            _component(temp, "Motion")
            temp.replace(path)
        result[path.name] = {"adjusted_keys": fixed, "backup": backup.name}
    return result


def _component(path, kind):
    data = _object(path)
    if kind not in ("Physics", "Motion", "Expression"):
        return
    if kind == "Expression":
        rows = _array(data.get("Parameters"), "Parameters")
        if any(not isinstance(row, dict) or not row.get("Id") or "Value" not in row for row in rows):
            raise ValueError(f"Invalid expression: {path.name}")
        return
    meta = data.get("Meta")
    if not isinstance(meta, dict):
        raise ValueError(f"Missing metadata: {path.name}")
    if kind == "Motion":
        curves = _array(data.get("Curves"), "Curves")
        counts, _ = _motion_counts(curves, path.name)
    else:
        settings = _array(data.get("PhysicsSettings"), "PhysicsSettings")
        if not all(isinstance(row, dict) for row in settings):
            raise ValueError(f"Invalid physics settings: {path.name}")
        counts = {"PhysicsSettingCount": len(settings)}
        for field, key in (("Input", "TotalInputCount"), ("Output", "TotalOutputCount"),
                           ("Vertices", "VertexCount")):
            counts[key] = sum(len(_array(row.get(field), field)) for row in settings)
    for key, expected in counts.items():
        if meta.get(key) != expected:
            raise ValueError(f"{key} mismatch: {path.name}")


def _runtime(entry, output):
    refs = _object(entry).get("FileReferences")
    if not isinstance(refs, dict) or _member(entry.parent, refs.get("Moc")) != output:
        raise ValueError(f"Wrong Moc reference: {entry.name}")
    textures = _array(refs.get("Textures"), "Textures")
    if not textures:
        raise ValueError("No runtime textures")
    for name in textures:
        path = _member(entry.parent, name)
        with Image.open(path, formats=["PNG"]) as image:
            image.load()
    for key in ("Physics", "DisplayInfo", "Pose", "UserData"):
        if key in refs:
            _component(_member(entry.parent, refs[key]), key)
    motions = refs.get("Motions", {})
    if not isinstance(motions, dict):
        raise ValueError("Invalid motion groups")
    groups = [("Expression", refs.get("Expressions", []))]
    groups.extend(("Motion", group) for group in motions.values())
    for kind, group in groups:
        for item in _array(group, "Expressions/Motions"):
            if not isinstance(item, dict):
                raise ValueError("Invalid expression or motion")
            _component(_member(entry.parent, item.get("File")), kind)
            if item.get("Sound"):
                _member(entry.parent, item["Sound"])


_SECRET = re.compile(r"(?<!\w)(?=[A-Za-z0-9_-]{16})(AIza|sk-|ghp_|gho_|xoxb-|xoxp-)[A-Za-z0-9_-]+")
_RUNTIME_JSON = (".model3.json", ".physics3.json", ".cdi3.json", ".exp3.json",
                 ".motion3.json", ".vtube.json")


def _json_files(folder):
    for path in folder.rglob("*"):
        if (path.suffix.lower() == ".json" and path.resolve().is_relative_to(folder)
                and path.is_file()):
            yield path


def _safe_name(path):
    return _SECRET.sub("[redacted]", path.name)


def scan_export_secret_errors(export, *, export_root=None) -> list[str]:
    if not export.output_path or not str(export.output_path).strip():
        return []
    errors = []
    try:
        output = Path(export.output_path).resolve()
        report = (Path(export.report_json_path).resolve()
                  if export.report_json_path and str(export.report_json_path).strip() else None)
        if not output.is_file() and not (report is not None and report.parent == output.parent
                                         and report.is_file()):
            return []
        for path in _json_files(export_root or output.parent):
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                errors.append(f"Cannot scan export JSON: {_safe_name(path)}")
                continue
            for prefix in sorted(set(_SECRET.findall(text))):
                errors.append(f"Potential secret ({prefix}) in {_safe_name(path)}")
    except (OSError, RuntimeError):
        errors.append("Cannot scan export directory")
    return errors


def _records(value):
    if isinstance(value, list):
        yield from (item for item in value if isinstance(item, dict))


def _physics_ids(data):
    for setting in _records(data.get("PhysicsSettings")):
        for direction, endpoint in (("Input", "Source"), ("Output", "Destination")):
            for item in _records(setting.get(direction)):
                ref = item.get(endpoint)
                if isinstance(ref, dict) and isinstance(ref.get("Id"), str) and ref["Id"]:
                    yield str(ref.get("Target")), ref["Id"]


def _runtime_references(folder, data, refs, info):
    params = set(info["parameter_ids"])
    for group in _records(data.get("Groups")):
        name = group.get("Name")
        if name in ("EyeBlink", "LipSync") and isinstance(group.get("Ids"), list):
            for ident in group["Ids"]:
                if isinstance(ident, str) and ident and ident not in params:
                    yield f"{name} parameter ID missing from moc3: {ident}"
    for item in _records(refs.get("Expressions")):
        path = _member(folder, item.get("File"))
        for row in _records(_object(path).get("Parameters")):
            ident = row.get("Id")
            if isinstance(ident, str) and ident not in params:
                yield f"Expression parameter ID missing from moc3 ({_safe_name(path)}): {ident}"
    textures = _array(refs.get("Textures", []), "Textures")
    for mesh in info["art_meshes"]:
        if mesh["texture_no"] >= len(textures):
            yield f"ArtMesh {mesh['id']} texture_no out of range: {mesh['texture_no']}"
    for member in textures:
        texture = _member(folder, member)
        stats = inspect_texture_bleed(texture)
        pct = stats["rim_nonblack_pct"]
        if stats["rim_pixels"] >= 64 and pct < 80:
            yield f"Texture missing RGB color-bleed on transparent rim ({_safe_name(texture)}: {pct}%)"


def inspect_moc3_runtime_warnings(export, *, skip_placeholder_metadata=False, export_root=None) -> list[str]:
    if not export.output_path or not str(export.output_path).strip():
        return []
    if export.target != "moc3":
        return []
    warnings = []
    try:
        output = Path(export.output_path).resolve()
        if not output.is_file():
            return []
        moc = output.read_bytes()
        # A header-only placeholder has no runtime metadata. Still check privacy.
        placeholder = skip_placeholder_metadata and moc == b"MOC3" + bytes(60)
        info = parse_moc3(moc)
        structured = bool(info["counts"])
        if len(moc) >= TABLE_END:
            warnings.extend(info["errors"] + info["warnings"])
        elif not placeholder and len(moc) >= 5 and moc[4] not in range(1, 7):
            warnings.append(f"Unexpected moc3 version byte: {moc[4]}")
        missing = set()
        for path in _json_files(export_root or output.parent):
            if not path.name.lower().endswith(_RUNTIME_JSON):
                continue
            try:
                text = path.read_text(encoding="utf-8-sig", errors="replace")
                if re.search(r"[/\\]+(?:users|home)[/\\]+", text, re.I):
                    warnings.append(f"Local user path leak in {_safe_name(path)}")
                if placeholder or not path.name.lower().endswith(".model3.json"):
                    continue
                data = _object(path)
                refs = data.get("FileReferences", {})
                if not isinstance(refs, dict):
                    refs = {}
                if refs.get("Moc") and _member(path.parent, refs["Moc"]) != output:
                    continue
                for name in ("EyeBlink", "LipSync"):
                    if not any(g.get("Name") == name and isinstance(g.get("Ids"), list)
                               and any(isinstance(i, str) and i.strip() for i in g["Ids"])
                               for g in _records(data.get("Groups"))):
                        warnings.append(f"Missing or empty {name} group in {_safe_name(path)}")
                if structured and info["counts"]:
                    warnings.extend(_runtime_references(path.parent, data, refs, info))
                if refs.get("Physics") and (b"Param" in moc or len(moc) > 64):
                    physics = _object(_member(path.parent, refs["Physics"]))
                    params, parts = set(info["parameter_ids"]), set(info["part_ids"])
                    by_target = {"Part": parts, "Parameter": params}
                    all_ids = params | parts
                    for target, ident in _physics_ids(physics):
                        if structured:
                            if ident not in by_target.get(target, all_ids):
                                missing.add(ident)
                        elif ident.encode() + b"\x00" not in moc:
                            missing.add(ident)
            except (OSError, ValueError, RuntimeError):
                warnings.append(f"Cannot inspect {_safe_name(path)}")
        if missing:
            example = _SECRET.sub("[redacted]", min(missing))
            if "/" in example or "\\" in example:
                example = "[redacted]"
            warnings.append(f"Physics IDs missing from moc3: {len(missing)} (example: {example})")
    except (OSError, RuntimeError):
        warnings.append("Cannot inspect moc3 export")
    return [_SECRET.sub("[redacted]", warning) for warning in warnings]


def artifact_errors(export, *, model_entry=None):
    """Check files on disk, including references absent from the compiler's file list."""
    if not export.output_path or not str(export.output_path).strip():
        return ["Missing export: empty output path"]
    secrets = scan_export_secret_errors(export, export_root=model_entry.parent if model_entry else None)
    if secrets:
        return secrets
    try:
        output = Path(export.output_path).resolve()
        folder = output.parent
        if not output.is_file() or not output.stat().st_size:
            return [f"Missing export: {output}"]
        if output.suffix.lower() != "." + export.target:
            return [f"Wrong export type: {output.name}"]
        if export.target in ("moc3", "cmo3"):
            magic = b"MOC3" if export.target == "moc3" else b"CAFF"
            with output.open("rb") as stream:
                if stream.read(4) != magic or output.stat().st_size < 64:
                    return [f"Invalid model header: {output.name}"]
        report = Path(export.report_json_path).resolve() if export.report_json_path else None
        members = []
        if report:
            if report.parent != folder:
                return ["Export report outside model directory"]
            data = _object(report)
            if data.get("target", export.target) != export.target:
                return ["Export report target mismatch"]
            members = [_member(folder, name) for name in _array(data.get("files", []), "files")]
            if "files" in data and output not in members:
                return ["Export report does not list the model"]
        if export.target == "moc3":
            entries = [p for p in members if p.name.lower().endswith(".model3.json")]
            if model_entry is not None:
                if not output.is_relative_to(model_entry.parent):
                    return ["Moc outside model directory"]
                entries = [_member(model_entry.parent, model_entry.name)]
            if not entries:
                entries = [_member(folder, output.stem + ".model3.json")]
            for entry in entries:
                _runtime(entry, output)
    except (OSError, ValueError, OverflowError, RuntimeError, SyntaxError, Image.DecompressionBombError) as exc:
        return [f"{export.target} verification failed: {exc}"]
    return []
