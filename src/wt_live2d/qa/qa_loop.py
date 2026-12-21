"""Bounded pose review, checkpointed repair and export verification."""

from decimal import Decimal
import inspect
import json
from pathlib import Path

from ..rigging.export_checks import artifact_errors
from ..rigging.auto_rigger import (
    parse_export_loss_report,
    DEFAULT_QA_POSES, export_target_artifact, render_qa_poses, save_project,
)
from ..rigging.psd2live_mcp import PSD2LiveError
from ..schema.qa import QAConfig, QAReport, QARoundRecord
from ..schema.rig import EditStep, ExportTargetReport, RigRunReport
from ..splitters.gemini_client import GoogleGenAIAdapter
from .detail import bilateral_ratio, inspect_details
from .metrics import (
    _frames, apply_soft_gate_bypasses, build_qa_contact_sheet, build_qa_edge_sheet,
    inspect_pose_renders, write_qa_html_report,
)
from .visual_reviewer import review_renders_with_gemini


def _verdict(record, exports, cfg, errors=()):
    record.export_errors = list(errors) + [e for item in exports for e in item.errors]
    record.export_warnings = [w for item in exports for w in item.warnings]
    if not record.pose_metrics:
        record.export_errors.append("No pose renders supplied")
    record.hard_metrics_passed = (
        bool(record.pose_metrics) and all(m.passed for m in record.pose_metrics)
        and not record.export_errors and (cfg.allow_export_warnings or not record.export_warnings)
    )
    review = record.visual_review
    record.passed = record.hard_metrics_passed and (
        not cfg.use_visual_review or
        (review is not None and review.passed and review.score >= cfg.min_visual_score)
    )


def _regression(old, new):
    def stats(record):
        metrics = record.pose_metrics
        return (sum(not m.passed for m in metrics), sum(m.interior_hole_ratio for m in metrics),
                next((m.neutral_mae for m in metrics if m.neutral_mae is not None), None))

    before, holes, mae = stats(old)
    after, new_holes, new_mae = stats(new)
    if after > before:
        return "more failed poses"
    if after == before and new_holes - holes > 1e-6:
        return "larger interior holes"
    if mae is not None and new_mae is not None and new_mae - mae > 0.5:
        return "neutral MAE increased"
    if old.visual_review and new.visual_review:
        # Compare the decimal scores as reported, including exact 0.1 drops.
        drop = Decimal(str(old.visual_review.score)) - Decimal(str(new.visual_review.score))
        if drop > Decimal("0.1"):
            return "visual score decreased"
    return None


def _rollback(client, record, reason):
    record.rollback_reason = reason
    try:
        client.rollback(record.checkpoint_id)
        record.rolled_back = True
    except PSD2LiveError as exc:
        record.rollback_reason += f" | rollback failed: {exc}"


def _publish(client, root, save_path, targets, exports, record, cfg):
    errors = []
    if save_path:
        try:
            save_project(client, save_path)
        except (PSD2LiveError, OSError) as exc:
            errors.append(f"Save failed: {exc}")
    updated = {item.target: item for item in exports}
    for target in targets or []:
        try:
            updated[target] = export_target_artifact(client, root, target)
        except (PSD2LiveError, OSError) as exc:
            updated[target] = ExportTargetReport(target=target, output_path="",
                                                 errors=[f"{target}: {exc}"])
    exports[:] = updated.values()
    _verdict(record, exports, cfg, errors)


def _edge_audit(record, root, rig_report, reference_path):
    metrics = record.pose_metrics
    if not metrics:
        return None
    index = next((i for i, m in enumerate(metrics) if m.pose_name == "neutral"), 0)
    metric = metrics[index]
    if not metric.width:
        return None
    image = metric.image_path
    if len(record.render_paths) == 1 and len(metrics) > 1:
        frames = _frames(record.render_paths, len(metrics), 3)
        image = next(frame for i, (_, frame, _) in enumerate(frames) if i == index)
        if image is None:
            return None
    regions = rig_report.regions if rig_report else {}
    if regions.get("face") and reference_path:
        from PIL import Image

        with Image.open(reference_path) as ref:
            scale = metric.width / ref.width, metric.height / ref.height
        regions = {"face": [round(v * scale[i % 2]) for i, v in enumerate(regions["face"])]}
    elif not reference_path:
        face = regions.get("face")
        if not (face and len(face) == 4 and 0 <= face[0] < face[2] <= metric.width
                and 0 <= face[1] < face[3] <= metric.height):
            regions = None
    return build_qa_edge_sheet(image, root / "qa_edge_sheet.png", regions=regions)


def run_qa_loop(out_dir, *, config: QAConfig | None = None, render_paths=None,
                rig_report: RigRunReport | None = None, rig_report_path=None,
                postprocess_report_path=None, reference_image_path=None, nine_view_sheet_path=None,
                mcp_client=None, gemini_client=None, pose_names=None, repair_planner=None,
                reexport_targets=None, save_project_path=None) -> QAReport:
    cfg = config or QAConfig()
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if rig_report is None and rig_report_path:
        rig_report = RigRunReport.model_validate_json(Path(rig_report_path).read_bytes())
    if render_paths is None and rig_report:
        render_paths = rig_report.render_paths
    paths = [str(p) for p in render_paths or []]
    viewport = rig_report.face_viewport if rig_report else []
    face_paths = (rig_report.face_render_paths if rig_report and paths == rig_report.render_paths
                  and len(viewport) == 4 else [])
    faces_by_round = {}
    detail_sheet = root / "qa_detail_sheet.png"
    include_audits = cfg.use_visual_review and cfg.review_include_audit_sheets

    def detail_options(round_face_paths, metrics):
        options = {"max_bilateral_asymmetry_ratio": cfg.max_bilateral_asymmetry_ratio}
        if round_face_paths and len(round_face_paths) == len(metrics):
            options.update(closeup_paths=round_face_paths, closeup_viewport=viewport)
        return options

    defaults = [p.name for p in DEFAULT_QA_POSES]
    names = pose_names
    if names is None and (len(paths) == len(defaults) or (rig_report and len(paths) == 1)):
        names = defaults
    exports = rig_report.exports if rig_report else []
    # Recheck saved packages without changing the historical rig report.
    if exports:
        exports = [item.model_copy(deep=True) for item in exports]
        for item in exports:
            if item.errors:
                continue
            item.errors.extend(artifact_errors(item))
            if item.report_json_path and not item.errors:
                warnings, errors, _ = parse_export_loss_report(Path(item.report_json_path))
                item.warnings = list(dict.fromkeys(item.warnings + warnings))
                item.errors.extend(errors)
    post = json.loads(Path(postprocess_report_path).read_bytes()) if postprocess_report_path else {}
    heatmap = post.get("heatmap_after_path")
    if heatmap:
        heatmap = Path(heatmap)
        if not heatmap.is_absolute() and not heatmap.exists():
            heatmap = Path(postprocess_report_path).resolve().parent / heatmap
    sheet = root / "qa_contact_sheet.png"
    records = []
    checkpoint = None
    edits = []
    active = None
    for index in range(1, cfg.max_repair_rounds + 2):
        try:
            metrics = inspect_pose_renders(paths, config=cfg, pose_names=names,
                                           reference_image_path=reference_image_path)
            faces_by_round[index] = face_paths
            detail_evidence = None
            if rig_report and rig_report.regions:
                # Missing feature regions can leave a sheet from an earlier round untouched.
                previous = detail_sheet.stat().st_mtime_ns if include_audits and detail_sheet.is_file() else None
                inspect_details(metrics, rig_report.regions, reference_image_path,
                                detail_sheet, **detail_options(face_paths, metrics))
                if include_audits and detail_sheet.is_file() and detail_sheet.stat().st_mtime_ns != previous:
                    detail_evidence = detail_sheet
            bypassed = apply_soft_gate_bypasses(metrics, cfg)
            diagnostics = {
                "max_stray_speck_pixels": max((m.stray_speck_pixels for m in metrics), default=0),
                "max_motion_hole_delta": max((m.motion_hole_delta for m in metrics), default=0.0),
                "bilateral_asymmetry_ratio": bilateral_ratio(metrics),
            }
            current = QARoundRecord(round_index=index, render_paths=paths, pose_metrics=metrics,
                                    hard_metrics_passed=False, passed=False,
                                    bypassed_gates=bypassed, diagnostics=diagnostics,
                                    bypass_reason=cfg.bypass_reason if bypassed else None,
                                    checkpoint_id=checkpoint, applied_edits=edits)
            # Repaired poses precede re-export. _publish checks the actual artifacts.
            round_exports = [] if index > 1 and reexport_targets else exports
            _verdict(current, round_exports, cfg)
            build_qa_contact_sheet(paths, sheet, pose_metrics=metrics)
            if cfg.use_visual_review:
                if gemini_client is None:
                    gemini_client = GoogleGenAIAdapter()
                evidence = {}
                if include_audits:
                    if detail_evidence is not None:
                        evidence["detail_sheet_path"] = detail_evidence
                    edge = _edge_audit(current, root, rig_report, reference_image_path)
                    if edge is not None:
                        evidence["edge_sheet_path"] = edge
                current.visual_review = review_renders_with_gemini(
                    gemini_client, contact_sheet_path=sheet, pose_metrics=metrics,
                    export_errors=current.export_errors, export_warnings=current.export_warnings,
                    reference_image_path=reference_image_path, nine_view_sheet_path=nine_view_sheet_path,
                    model=cfg.reviewer_model, **evidence)
                _verdict(current, round_exports, cfg)
        except (OSError, RuntimeError, ValueError) as exc:
            if checkpoint:
                try:
                    mcp_client.rollback(checkpoint)
                except PSD2LiveError as rollback_error:
                    exc.add_note(f"QA rollback failed: {rollback_error}")
            raise
        records.append(current)
        if index > 1:
            regression = None if current.passed else _regression(records[-2], current)
            if regression:
                _rollback(mcp_client, current, f"Regression: {regression}")
                break
        active = current
        if current.passed or mcp_client is None or index > cfg.max_repair_rounds:
            break
        if repair_planner is not None:
            candidates = repair_planner(current)
        else:
            candidates = current.visual_review.proposed_edits if current.visual_review else []
        edits = [EditStep.model_validate(edit) for edit in candidates or []]
        if not edits:
            break
        if not mcp_client.project_id or not mcp_client.state:
            mcp_client.inspect()
        if rig_report and rig_report.project_id != mcp_client.project_id:
            raise ValueError("QA project does not match the active MCP project")
        checkpoint = mcp_client.checkpoint(f"pre-qa-repair-{index}")
        try:
            mcp_client.apply_edits(edits, summary=f"wt-live2d qa repair round {index}",
                                   preview_first=True)
            round_dir = root / "renders" / f"qa_round_{index+1:02}"
            paths = render_qa_poses(mcp_client, cfg, round_dir)
            face_paths = []
            if (len(viewport) == 4 and all(type(v) is int for v in viewport)
                    and "viewport_rect" in inspect.signature(render_qa_poses).parameters):
                face_cfg = cfg.model_copy(update={
                    "pose_target_long_edge": min(2048, max(1024, cfg.pose_target_long_edge))
                })
                face_paths = render_qa_poses(mcp_client, face_cfg, round_dir,
                                             viewport_rect=tuple(viewport), filename_prefix="face_poses")
            names = defaults
        except (PSD2LiveError, OSError, ValueError) as exc:
            failed_round = QARoundRecord(round_index=index + 1, checkpoint_id=checkpoint,
                                         applied_edits=edits, hard_metrics_passed=False, passed=False)
            _rollback(mcp_client, failed_round, str(exc))
            records.append(failed_round)
            break

    last = records[-1]
    # A failed checkout leaves the live state unknown. Never overwrite saved files then.
    uncertain = last.rollback_reason is not None and not last.rolled_back
    final = last if uncertain else active
    final_face_paths = faces_by_round.get(final.round_index, [])
    if final is not last:
        build_qa_contact_sheet(final.render_paths, sheet, pose_metrics=final.pose_metrics)
        if rig_report and rig_report.regions:
            inspect_details([m.model_copy(deep=True) for m in final.pose_metrics], rig_report.regions,
                            reference_image_path, detail_sheet,
                            **detail_options(final_face_paths, final.pose_metrics))
    if final.round_index > 1 and not uncertain:
        if save_project_path or reexport_targets:
            _publish(mcp_client, root, save_project_path, reexport_targets, exports, final, cfg)
        if rig_report:
            rig_report.exports = exports
            rig_report.render_paths = final.render_paths
            rig_report.face_render_paths = final_face_paths
            if not final_face_paths:
                rig_report.face_viewport = []
            rig_report.final_state = mcp_client.state
    passed = final.passed and not uncertain
    summary = f"QA {'PASS' if passed else 'FAIL'} after {len(records)} round(s)"
    if last.rollback_reason:
        summary += " | " + last.rollback_reason
    edge = _edge_audit(final, root, rig_report, reference_image_path)
    report = QAReport(passed=passed, rounds_executed=len(records), max_repair_rounds=cfg.max_repair_rounds,
                      edge_sheet_path=str(edge) if edge else None,
                      bypassed_gates=final.bypassed_gates, bypass_reason=final.bypass_reason,
                      allow_export_warnings=cfg.allow_export_warnings,
                      use_visual_review=cfg.use_visual_review, min_visual_score=cfg.min_visual_score,
                      final_score=final.visual_review.score if final.visual_review else None,
                      rounds=records, contact_sheet_path=str(sheet), html_report_path=str(root / "qa_report.html"),
                      postprocess_mae_after=post.get("mae_after"), summary=summary)
    audit = post.get("pre_rig_audit")
    if audit:
        audit = dict(audit)
        for key in ("cyan_preview_path", "exposure_map_path"):
            if audit.get(key) and not Path(audit[key]).is_absolute():
                audit[key] = Path(postprocess_report_path).resolve().parent / audit[key]
    write_qa_html_report(report, report.html_report_path, reference_image_path=reference_image_path,
                         heatmap_after_path=heatmap, pre_rig_audit=audit,
                         layer_diagnostics=post.get("layer_diagnostics"))
    (root / "qa_report.json").write_text(report.model_dump_json(indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    return report
