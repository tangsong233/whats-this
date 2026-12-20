"""Read-only verification of PSD2Live exports on the shared filesystem."""

import hashlib
import json
import math
from pathlib import Path, PureWindowsPath

from PIL import Image

from ..postprocess.psd_builder import staging_directory


def _object(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return data


def _member(folder, name):
    if not isinstance(name, str) or not name or PureWindowsPath(name).anchor or ":" in name:
        raise ValueError(f"Invalid export member: {name!r}")
    path = (folder / name).resolve()
    if ".." in PureWindowsPath(name).parts or not path.is_relative_to(folder):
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


def artifact_errors(export):
    """Check files on disk, including references absent from the compiler's file list."""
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
            if not entries:
                entries = [_member(folder, output.stem + ".model3.json")]
            for entry in entries:
                _runtime(entry, output)
    except (OSError, ValueError, OverflowError, RuntimeError, SyntaxError, Image.DecompressionBombError) as exc:
        return [f"{export.target} verification failed: {exc}"]
    return []
