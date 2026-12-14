"""Bounded pose review, checkpointed repair and export verification."""

from decimal import Decimal
import json
from pathlib import Path

from ..rigging.auto_rigger import (
    DEFAULT_QA_POSES, export_target_artifact, render_qa_poses, save_project,
)
from ..rigging.psd2live_mcp import PSD2LiveError
from ..schema.qa import QAConfig, QAReport, QARoundRecord
from ..schema.rig import EditStep, ExportTargetReport, RigRunReport
from ..splitters.gemini_client import GoogleGenAIAdapter
from .metrics import build_qa_contact_sheet, inspect_pose_renders, write_qa_html_report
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
    defaults = [p.name for p in DEFAULT_QA_POSES]
    names = pose_names
    if names is None and (len(paths) == len(defaults) or (rig_report and len(paths) == 1)):
        names = defaults
    exports = rig_report.exports if rig_report else []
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
            current = QARoundRecord(round_index=index, render_paths=paths, pose_metrics=metrics,
                                    hard_metrics_passed=False, passed=False,
                                    checkpoint_id=checkpoint, applied_edits=edits)
            # Repaired poses precede re-export. _publish checks the actual artifacts.
            round_exports = [] if index > 1 and reexport_targets else exports
            _verdict(current, round_exports, cfg)
            build_qa_contact_sheet(paths, sheet, pose_metrics=metrics)
            if cfg.use_visual_review:
                if gemini_client is None:
                    gemini_client = GoogleGenAIAdapter()
                current.visual_review = review_renders_with_gemini(
                    gemini_client, contact_sheet_path=sheet, pose_metrics=metrics,
                    export_errors=current.export_errors, export_warnings=current.export_warnings,
                    reference_image_path=reference_image_path, nine_view_sheet_path=nine_view_sheet_path,
                    model=cfg.reviewer_model)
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
            paths = render_qa_poses(mcp_client, cfg, root / "renders" / f"qa_round_{index+1:02}")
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
    if final is not last:
        build_qa_contact_sheet(final.render_paths, sheet, pose_metrics=final.pose_metrics)
    if final.round_index > 1 and not uncertain:
        if save_project_path or reexport_targets:
            _publish(mcp_client, root, save_project_path, reexport_targets, exports, final, cfg)
        if rig_report:
            rig_report.render_paths = final.render_paths
            rig_report.final_state = mcp_client.state
    passed = final.passed and not uncertain
    summary = f"QA {'PASS' if passed else 'FAIL'} after {len(records)} round(s)"
    if last.rollback_reason:
        summary += " | " + last.rollback_reason
    report = QAReport(passed=passed, rounds_executed=len(records), max_repair_rounds=cfg.max_repair_rounds,
                      final_score=final.visual_review.score if final.visual_review else None,
                      rounds=records, contact_sheet_path=str(sheet), html_report_path=str(root / "qa_report.html"),
                      postprocess_mae_after=post.get("mae_after"), summary=summary)
    write_qa_html_report(report, report.html_report_path, reference_image_path=reference_image_path,
                         heatmap_after_path=heatmap)
    (root / "qa_report.json").write_text(report.model_dump_json(indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    return report
