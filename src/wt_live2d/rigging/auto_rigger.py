"""Run the checkpointed PSD2Live modelling stage on a shared local filesystem."""

from contextlib import nullcontext
import json
from pathlib import Path
from typing import Any

from ..schema.rig import EditStep, ExportTargetReport, PoseSpec, RigConfig, RigRunReport
from .export_checks import (artifact_errors, inspect_moc3_runtime_warnings,
                            normalize_new_motions, scan_export_secret_errors)
from .psd2live_mcp import PSD2LiveError, PSD2LiveMCPClient, PSD2LiveRigError


DEFAULT_QA_POSES = [
    PoseSpec(name="neutral", parameters={}),
    PoseSpec(name="angle_x_left", parameters={"ParamAngleX": -30}),
    PoseSpec(name="angle_x_right", parameters={"ParamAngleX": 30}),
    PoseSpec(name="angle_y_up", parameters={"ParamAngleY": 20}),
    PoseSpec(name="angle_y_down", parameters={"ParamAngleY": -20}),
    PoseSpec(name="diag_up_left", parameters={"ParamAngleX": -30, "ParamAngleY": 20}),
    PoseSpec(name="blink", parameters={"ParamEyeLOpen": 0, "ParamEyeROpen": 0}),
    PoseSpec(name="smile_open", parameters={
        "ParamEyeLSmile": 1, "ParamEyeRSmile": 1, "ParamMouthForm": 1, "ParamMouthOpenY": 1,
    }),
    PoseSpec(name="angle_z_tilt", parameters={"ParamAngleZ": 25}),
]


def parse_export_loss_report(report_path: Path) -> tuple[list[str], list[str], dict[str, Any]]:
    try:
        raw = json.loads(report_path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return [f"Missing export report: {report_path}"], [], {}
    except (ValueError, OSError) as exc:
        return [], [f"Cannot read JSON report {report_path}: {exc}"], {}
    if not isinstance(raw, dict):
        return [], [f"Expected JSON object in {report_path}"], {}

    def messages(key):
        items = raw.get(key) or []
        if not isinstance(items, list):
            items = [items]
        return [str(item.get("message", item) if isinstance(item, dict) else item)
                for item in items]

    if "losses" in raw:
        warnings, errors, summary = _summarize_losses(raw)
        return warnings + messages("warnings"), errors, summary
    summary = raw.get("loss_summary", raw.get("loss", raw.get("summary", raw)))
    return messages("warnings"), messages("errors"), summary if isinstance(summary, dict) else raw


def _summarize_losses(raw: dict[str, Any]) -> tuple[list[str], list[str], dict[str, Any]]:
    """Group the exporter's per-object loss records into a compact summary."""
    losses = raw.get("losses") or []
    if not isinstance(losses, list):
        losses = [losses]
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    by_handling: dict[str, int] = {}
    by_feature: dict[str, int] = {}
    for item in losses:
        if not isinstance(item, dict):
            item = {"object": "", "feature": "", "handling": "", "note": str(item)}
        feature, handling = str(item.get("feature") or ""), str(item.get("handling") or "")
        groups.setdefault((feature, handling), []).append(item)
        by_handling[handling] = by_handling.get(handling, 0) + 1
        by_feature[feature] = by_feature.get(feature, 0) + 1
    warnings = []
    for (feature, handling), items in groups.items():
        example = items[0]
        detail = f"; e.g. {example.get('object')}: {example.get('note')}" if example.get("object") else ""
        warnings.append(f"{feature or 'loss'} {handling or 'reported'} for {len(items)} object(s){detail}")
    summary = {"compiler": raw.get("compiler"), "target": raw.get("target"),
               "total": len(losses), "by_handling": by_handling, "by_feature": by_feature}
    errors = raw.get("errors") or []
    if not isinstance(errors, list):
        errors = [errors]
    return warnings, [str(item.get("message", item) if isinstance(item, dict) else item)
                      for item in errors], summary


def _write(client, operation, **request):
    return client.call(operation, request, include_context=True, with_request_id=True).data


REFERENCE_LAYER_PREFIX = "wtref"
_REFERENCE_LAYER_PREFIXES = (f"{REFERENCE_LAYER_PREFIX}_", "refgrid_")


def model_layer_ids(client):
    """Layer IDs to composite in a multi-pose sheet (the reference grid excluded).

    The nine-view reference layers are keyed to specific poses, so only the
    matching reference layer is visible per pose.  Leaving the composition to
    local visibility would therefore yield a different layer set per pose and
    PSD2Live rejects the sheet.  Pinning the model layers explicitly keeps the
    composition identical across poses.
    """
    try:
        overview = client.overview(limit=500).data
    except (PSD2LiveError, AttributeError):
        return []
    layers = overview.get("layers") if isinstance(overview, dict) else None
    items = layers.get("items", []) if isinstance(layers, dict) else (layers or [])
    ids = []
    for item in items:
        if not isinstance(item, dict):
            continue
        layer_id = item.get("id")
        if item.get("visible") is False or not layer_id or str(layer_id).startswith(_REFERENCE_LAYER_PREFIXES):
            continue
        ids.append(str(layer_id))
    return ids


def _author(client, config, report, sheet, edits):
    if config.attach_nine_view_grid and sheet and Path(sheet).is_file():
        material = _write(client, "material_import", paths=[str(Path(sheet).resolve())])
        material_id = material.get("material_id") or material.get("id")
        if not material_id:
            material_id = next((
                str(item).split(":", 1)[1] for item in (material.get("changed") or [])
                if isinstance(item, str) and item.startswith("material:")
            ), None)
        if not material_id:
            raise PSD2LiveError("material_import: missing material ID")
        _write(client, "reference_place_grid", material_id=material_id,
               x_parameter="ParamAngleX", y_parameter="ParamAngleY",
               x_values=[-30, 0, 30], y_values=[20, 0, -20], rows=3, columns=3,
               id_prefix=REFERENCE_LAYER_PREFIX)
        report.nine_view_attached = True
    for preset in config.simulation_presets:
        _write(client, "model_apply_preset", preset=preset)
        report.applied_presets.append(preset)
    if edits:
        client.apply_edits(edits, summary="wt-live2d auto-rig edits", preview_first=True)


def rig_connection(cfg, client=None):
    return nullcontext(client) if client is not None else PSD2LiveMCPClient(
        cfg.endpoint, cfg.token, timeout_seconds=cfg.timeout_seconds,
        job_poll_timeout_ms=cfg.job_poll_timeout_ms, max_job_wait_seconds=cfg.max_job_wait_seconds,
    )


def save_project(client, path):
    path = Path(path).resolve()
    _write(client, "project_save_as", path=str(path))
    if not path.is_file():
        raise PSD2LiveError(f"Missing saved project: {path}")
    return path


def face_viewport_rect(regions: dict, canvas_size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    face = regions.get("face") if isinstance(regions, dict) else None
    if not isinstance(face, (tuple, list)) or len(face) != 4:
        return None
    if not isinstance(canvas_size, (tuple, list)) or len(canvas_size) != 2:
        return None
    if any(type(v) is not int for v in (*face, *canvas_size)):
        return None
    x0, y0, x1, y1 = face
    w, h = canvas_size
    if max(0, x0) >= min(w, x1) or max(0, y0) >= min(h, y1):
        return None
    px, py = max(16, (x1-x0)//2), max(16, (y1-y0)//3)
    left, top = max(0, x0-px), max(0, y0-py)
    return left, top, min(w, x1+px)-left, min(h, y1+py)-top


def _canvas_size(project):
    canvas = project.get("canvas") or project
    if isinstance(canvas, (list, tuple)) and len(canvas) == 2:
        width, height = canvas
    elif isinstance(canvas, dict):
        width = canvas.get("width", project.get("canvas_width"))
        height = canvas.get("height", project.get("canvas_height"))
    else:
        width = project.get("canvas_width")
        height = project.get("canvas_height")
    if not width or not height:
        raise PSD2LiveError("workspace_inspect: missing canvas dimensions")
    return width, height


def render_qa_poses(client, config, folder, project=None, *, viewport_rect=None, filename_prefix="poses"):
    if not filename_prefix or any(c in filename_prefix for c in "/\\:"):
        raise ValueError("Invalid filename prefix")
    if viewport_rect is not None:
        left, top, width, height = viewport_rect
        if width <= 0 or height <= 0:
            raise ValueError("Viewport dimensions must be positive")
    else:
        left = top = 0
        if project is None:
            inspected = client.inspect().data
            project = {**client.overview().data, **inspected, **inspected.get("project", {})}
        width, height = _canvas_size(project)
    # view_render_poses is a pure read: it takes no project_id or state.
    request = {
        "viewport": {"mode": "canvas_rect", "left": left, "top": top, "width": width, "height": height},
        "poses": [pose.parameters for pose in DEFAULT_QA_POSES],
        "columns": 3, "target_long_edge": config.pose_target_long_edge,
    }
    layer_ids = model_layer_ids(client)
    if layer_ids:
        request["include_layer_ids"] = layer_ids
    result = client.call("view_render_poses", request)
    if not result.images:
        raise PSD2LiveError("view_render_poses: missing PNG content")
    images = _pose_images(result) or list(result.images)
    paths = []
    folder.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images):
        if not image.startswith(b"\x89PNG\r\n\x1a\n"):
            raise PSD2LiveError("view_render_poses: expected PNG")
        path = folder / f"{filename_prefix}_{index + 1:02}.png"
        path.write_bytes(image)
        paths.append(str(path))
    return paths


def _pose_images(result):
    """Split a labeled pose sheet into per-pose PNGs using the tile rectangles.

    The sheet carries a caption bar per row that is not part of any tile, so the
    images must be cut at ``tiles[].imageRect`` rather than by dividing the sheet
    evenly.  Returns None when the reply is already one image per pose.
    """
    images = list(result.images)
    tiles = (result.data or {}).get("tiles") if isinstance(result.data, dict) else None
    if len(images) != 1 or not isinstance(tiles, list) or not tiles:
        return None
    from io import BytesIO

    from PIL import Image

    with Image.open(BytesIO(images[0])) as sheet:
        sheet = sheet.convert("RGBA")
        crops = []
        for tile in tiles:
            rect = tile.get("imageRect") if isinstance(tile, dict) else None
            if not isinstance(rect, (list, tuple)) or len(rect) != 4:
                raise PSD2LiveError("view_render_poses: invalid tile rectangles")
            left, top, width, height = (round(float(value)) for value in rect)
            left, top = max(0, left), max(0, top)
            right, bottom = min(sheet.width, left + width), min(sheet.height, top + height)
            if right <= left or bottom <= top:
                raise PSD2LiveError("view_render_poses: empty tile rectangle")
            buffer = BytesIO()
            sheet.crop((left, top, right, bottom)).save(buffer, format="PNG")
            crops.append(buffer.getvalue())
        return crops


def export_target_artifact(client, root, target):
    folder = root / "exports" / target
    folder.mkdir(parents=True, exist_ok=True)
    pattern = f"*.{target}.report.json"
    previous = {p: p.stat().st_mtime_ns for p in folder.rglob("*")
                if p.is_file() and p.name.lower().endswith((f".{target}", f".{target}.report.json", ".motion3.json"))}
    data = _write(client, "project_export_target", target=target, output_directory=str(folder))
    directory = Path(data.get("directory") or ".")
    if not directory.is_absolute():
        directory = folder / directory
    files = [str(item) for item in (data.get("files") or [])]
    output_hint = data.get("output_path") or data.get("path")
    report_hint = data.get("report_json_path") or data.get("report_path")
    if output_hint:
        output = Path(output_hint)
    else:
        chosen = next((name for name in files if Path(name).name == f"model.{target}"), None)
        if chosen is None:
            chosen = next((name for name in files
                           if Path(name).suffix.lower() == f".{target}".lower()
                           and len(Path(name).parts) == 1), None)
        output = directory / (chosen or f"model.{target}")
    if not output.is_absolute():
        output = folder / output
    report = Path(report_hint) if report_hint else Path(f"{output}.report.json")
    if not report.is_absolute():
        report = folder / report
    # Some exporters choose a basename and return no file list. Ignore old sidecars.
    if not output_hint and not files:
        fresh = [p for p in folder.glob(pattern) if previous.get(p) != p.stat().st_mtime_ns]
        if report not in fresh and len(fresh) == 1:
            report = fresh[0]
            output = report.with_name(report.name.removesuffix(".report.json"))
    if not all(p.resolve().is_relative_to(folder.resolve()) for p in (output, report)):
        return ExportTargetReport(target=target, output_path=str(output),
                                  errors=["Exporter returned a path outside the target directory"])
    # Do not copy a contaminated report into warnings or loss_summary.
    candidate = ExportTargetReport(
        target=target, output_path=str(output), report_json_path=str(report) if report.is_file() else None,
    )
    candidate.errors.extend(scan_export_secret_errors(candidate))
    if candidate.errors:
        return candidate
    warnings, errors, summary = parse_export_loss_report(report)
    for path in (output, report):
        if path in previous and path.is_file() and previous[path] == path.stat().st_mtime_ns:
            errors.append(f"Export unchanged, may be stale: {path}")
    if target == "moc3" and not errors and report.is_file() and output.is_file():
        try:
            fixes = normalize_new_motions(report, previous)
            if fixes:
                summary["timing_repairs"] = fixes
        except (OSError, ValueError, OverflowError) as exc:
            errors.append(f"Motion timing check failed: {exc}")
    result = ExportTargetReport(
        target=target, output_path=str(output), report_json_path=str(report) if report.is_file() else None,
        warnings=warnings, errors=errors, loss_summary=summary,
    )
    result.errors.extend(artifact_errors(result))
    runtime = inspect_moc3_runtime_warnings(result, skip_placeholder_metadata=True)
    result.warnings = list(dict.fromkeys(result.warnings + runtime))
    return result


def reconstruction_for(psd):
    import hashlib

    path = psd.with_name("postprocess_report.json")
    if psd.name != "model.psd" or not path.is_file():
        return {}
    info = json.loads(path.read_bytes()).get("reconstruction", {})
    if info.get("parts"):
        with psd.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info.get("psd_sha256"):
                raise ValueError("PSD changed after reconstruction. Rebuild it before binding.")
        return info
    return {}


def bind_parts(client, info):
    from .roles import role_edits

    layers = client.overview(limit=500).data["layers"]["items"]
    edits = role_edits(layers, info["parts"])
    if (len(edits) < 2 or len(edits)-1 != len(info["parts"])
            or {l["name"] for l in layers} != set(info["parts"])
            or len({l["id"] for l in layers}) != len(layers)):
        raise PSD2LiveError("Imported PSD layer names do not match the reconstruction manifest")
    # PSD2Live 3.13.2 exposes classification and regeneration only in apply_edits.
    # Validate generated roles after the atomic edit; the caller owns a rollback checkpoint.
    client.apply_edits(edits, "Bind reconstructed parts", preview_first=False)
    actual = client.overview(limit=500).data["layers"]["items"]
    expected = {e.request["layer_id"]: (e.request["role"], e.request["side"]) for e in edits[:-1]}
    matched = [l for l in actual if l["id"] in expected and expected[l["id"]] == (l["role"], l["side"])]
    if len(matched) != len(expected):
        raise PSD2LiveError("Generated layer roles differ from requested bindings")
    return len(matched)


def run_auto_rig(psd_path, out_dir, *, config: RigConfig | None = None,
                 client: PSD2LiveMCPClient | None = None,
                 nine_view_sheet_path: str | Path | None = None,
                 extra_edits: list[EditStep] | None = None) -> RigRunReport:
    psd = Path(psd_path).resolve()
    if not psd.is_file() or psd.suffix.lower() != ".psd":
        raise ValueError(f"Expected an existing .psd file: {psd}")
    cfg = config or RigConfig()
    root = Path(out_dir).resolve()
    info = reconstruction_for(psd)
    connection = rig_connection(cfg, client)
    with connection as mcp:
        root.mkdir(parents=True, exist_ok=True)
        before = mcp.overview().data
        state = before.get("state") or mcp.state
        if not state:
            raise PSD2LiveError("workspace_overview: missing state before PSD import")
        import_request = {
            "path": str(psd), "modifiers": cfg.modifiers, "discard_unsaved": False, "state": state,
            "project_id": before.get("project_id") or mcp.project_id,
        }
        if info and cfg.modifiers == "recommended":
            import_request.update(modifiers="custom", preset=dict(
                headStrength=cfg.head_strength, bodyStrength=cfg.body_strength,
                featureDisplacement=True, mouthOutline=cfg.mouth_outline,
                motionBasic=True, motionSkeleton=True, clothing=True, eyeJelly=True,
                frontHair="SIMULATION", backHair=cfg.back_hair_mode))
        mcp.call("project_import_psd", import_request, with_request_id=True)
        inspected = mcp.inspect().data
        overview = mcp.overview().data
        project = {**overview, **inspected, **inspected.get("project", {})}
        if not mcp.project_id or not mcp.state:
            raise PSD2LiveError("Missing project_id or state after PSD import")
        report = RigRunReport(
            project_id=mcp.project_id, initial_state=mcp.state, final_state=mcp.state,
            psd_path=str(psd), workspace_quality=project.get("quality", project.get("workspace_quality", {})),
        )
        try:
            if mcp.inspect(scope="generation").data.get("generated") is False:
                _write(mcp, "rig_generate")
            report.checkpoint_id = mcp.checkpoint("pre-auto-rig")
            try:
                if info:
                    report.bound_parts = bind_parts(mcp, info)
                    report.workspace_quality = mcp.inspect().data.get("quality", {})
                    report.regions = info["regions"]
                _author(mcp, cfg, report, nine_view_sheet_path, extra_edits)
            except (PSD2LiveError, ValueError, OSError) as exc:
                report.rollback_reason = str(exc)
                try:
                    mcp.rollback(report.checkpoint_id)
                    report.rolled_back = True
                except PSD2LiveError as rollback_error:
                    report.rollback_reason += f" | rollback failed: {rollback_error}"
                raise PSD2LiveRigError(report.rollback_reason, report) from exc

            if cfg.render_poses:
                render_cfg = cfg.model_copy(update={"pose_target_long_edge": 4096}) if info else cfg
                report.render_paths = render_qa_poses(mcp, render_cfg, root / "renders", project)
            if cfg.render_poses and info and cfg.render_face_closeup:
                face_rect = face_viewport_rect(info["regions"], _canvas_size(project))
                if face_rect:
                    render_cfg_face = cfg.model_copy(update={
                        "pose_target_long_edge": min(2048, max(1024, cfg.pose_target_long_edge))
                    })
                    report.face_render_paths = render_qa_poses(
                        mcp, render_cfg_face, root / "renders", project,
                        viewport_rect=face_rect, filename_prefix="face_poses")
                    report.face_viewport = list(face_rect)
            if cfg.save_project:
                report.project_file_path = str(save_project(mcp, root / "model.psd2live"))
            for target in cfg.export_targets:
                report.exports.append(export_target_artifact(mcp, root, target))
        finally:
            report.final_state = mcp.state
            (root / "rig_report.json").write_text(
                report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n",
            )
        return report
