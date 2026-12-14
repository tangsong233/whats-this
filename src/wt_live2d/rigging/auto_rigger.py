"""Run the checkpointed PSD2Live modelling stage on a shared local filesystem."""

from contextlib import nullcontext
import json
from pathlib import Path
from typing import Any

from ..schema.rig import EditStep, ExportTargetReport, PoseSpec, RigConfig, RigRunReport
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

    summary = raw.get("loss_summary", raw.get("loss", raw.get("summary", raw)))
    return messages("warnings"), messages("errors"), summary if isinstance(summary, dict) else raw


def _write(client, operation, **request):
    return client.call(operation, request, include_context=True, with_request_id=True).data


def _author(client, config, report, sheet, edits):
    if config.attach_nine_view_grid and sheet and Path(sheet).is_file():
        material = _write(client, "material_import", path=str(Path(sheet).resolve()))
        material_id = material.get("material_id") or material.get("id")
        if not material_id:
            raise PSD2LiveError("material_import: missing material ID")
        _write(client, "reference_place_grid", material_id=material_id, rows=3, columns=3)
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


def render_qa_poses(client, config, folder, project=None):
    if project is None:
        inspected = client.inspect().data
        project = {**client.overview().data, **inspected, **inspected.get("project", {})}
    canvas = project.get("canvas") or project
    width = canvas.get("width", project.get("canvas_width"))
    height = canvas.get("height", project.get("canvas_height"))
    if not width or not height:
        raise PSD2LiveError("workspace_inspect: missing canvas dimensions")
    result = client.call("view_render_poses", {
        "viewport": {"mode": "canvas_rect", "left": 0, "top": 0, "width": width, "height": height},
        "poses": [pose.parameters for pose in DEFAULT_QA_POSES],
        "columns": 3, "target_long_edge": config.pose_target_long_edge,
    }, include_context=True)
    if not result.images:
        raise PSD2LiveError("view_render_poses: missing PNG content")
    paths = []
    folder.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(result.images):
        if not image.startswith(b"\x89PNG\r\n\x1a\n"):
            raise PSD2LiveError("view_render_poses: expected PNG")
        path = folder / f"poses_{index + 1:02}.png"
        path.write_bytes(image)
        paths.append(str(path))
    return paths


def export_target_artifact(client, root, target):
    folder = root / "exports" / target
    folder.mkdir(parents=True, exist_ok=True)
    requested = folder / f"model.{target}"
    pattern = f"*.{target}.report.json"
    previous = {p: p.stat().st_mtime_ns for p in folder.glob(pattern)}
    data = _write(client, "project_export_target", target=target, path=str(requested))
    output_hint = data.get("output_path") or data.get("path")
    report_hint = data.get("report_json_path") or data.get("report_path")
    output = Path(output_hint or requested)
    if not output.is_absolute():
        output = folder / output
    report = Path(report_hint or f"{output}.report.json")
    if not report.is_absolute():
        report = folder / report
    # Some exporters choose a basename and return no paths. Ignore old sidecars.
    if not output_hint and not report_hint:
        fresh = [p for p in folder.glob(pattern) if previous.get(p) != p.stat().st_mtime_ns]
        if report not in fresh and len(fresh) == 1:
            report = fresh[0]
    if not output_hint and report.name.endswith(f".{target}.report.json"):
        output = report.with_name(report.name.removesuffix(".report.json"))
    warnings, errors, summary = parse_export_loss_report(report)
    if report in previous and report.is_file() and previous[report] == report.stat().st_mtime_ns:
        warnings.append(f"Export report unchanged, may be stale: {report}")
    if not output.is_file():
        errors.append(f"Missing export: {output}")
    return ExportTargetReport(
        target=target, output_path=str(output), report_json_path=str(report) if report.is_file() else None,
        warnings=warnings, errors=errors, loss_summary=summary,
    )


def run_auto_rig(psd_path, out_dir, *, config: RigConfig | None = None,
                 client: PSD2LiveMCPClient | None = None,
                 nine_view_sheet_path: str | Path | None = None,
                 extra_edits: list[EditStep] | None = None) -> RigRunReport:
    psd = Path(psd_path).resolve()
    if not psd.is_file() or psd.suffix.lower() != ".psd":
        raise ValueError(f"Expected an existing .psd file: {psd}")
    cfg = config or RigConfig()
    root = Path(out_dir).resolve()
    connection = rig_connection(cfg, client)
    with connection as mcp:
        root.mkdir(parents=True, exist_ok=True)
        mcp.call("project_import_psd", {
            "path": str(psd), "modifiers": cfg.modifiers, "discard_unsaved": True,
        }, with_request_id=True)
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
            if project.get("generated", (project.get("rig") or {}).get("generated")) is False:
                _write(mcp, "rig_generate")
            report.checkpoint_id = mcp.checkpoint("pre-auto-rig")
            try:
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
                report.render_paths = render_qa_poses(mcp, cfg, root / "renders", project)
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
