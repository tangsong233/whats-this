import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from test_auto_rigger import psd
from test_psd2live_mcp import service
from test_split_pipeline import OfflineClient
from wt_live2d.cli import main
from wt_live2d.qa.metrics import inspect_pose_renders
from wt_live2d.qa.qa_loop import run_qa_loop
from wt_live2d.schema.qa import QAConfig, QAReport, VisualReviewResult
from wt_live2d.schema.rig import EditStep, ExportTargetReport, RigRunReport
from wt_live2d.splitters import gemini_client


def pose(root, name="pose", box=(12, 16, 51, 95), hole=0, color="blue"):
    frame = Image.new("RGBA", (64, 96))
    draw = ImageDraw.Draw(frame)
    if box:
        draw.rectangle(box, fill=color)
    if hole:
        draw.rectangle((24, 32, 23+hole, 31+hole), fill=(0, 0, 0, 0))
    path = root / (name + ".png")
    frame.save(path)
    return path


def test_alpha_and_reference(workspace):
    good = pose(workspace)
    bad = pose(workspace, "hole", hole=8)
    ref = pose(workspace, "ref", color="red")
    a, b = inspect_pose_renders([good, bad], pose_names=["neutral", "blink"], reference_image_path=ref)
    assert a.alpha_ratio == pytest.approx(3200/6144)
    assert a.border_clip_ratio == 0 and a.neutral_mae == pytest.approx(170)
    assert a.failures == ["neutral_mae above maximum"]
    assert b.interior_hole_pixels == 64 and b.interior_hole_ratio == pytest.approx(.02)
    assert b.neutral_mae is None and not b.passed
    c, = inspect_pose_renders([good], pose_names=["front"], reference_image_path=good)
    assert c.passed and c.neutral_mae == 0


def test_reference_gap_is_not_an_interior_hole(workspace):
    ring = Image.new("RGBA", (64, 96))
    draw = ImageDraw.Draw(ring)
    draw.rectangle((12, 16, 51, 95), fill="blue")
    draw.rectangle((20, 30, 44, 70), fill=(0, 0, 0, 0))
    path = workspace / "ring.png"
    ring.save(path)
    plain, = inspect_pose_renders([path], pose_names=["neutral"])
    assert plain.interior_hole_pixels == 25 * 41 and not plain.passed
    metric, = inspect_pose_renders([path], pose_names=["neutral"], reference_image_path=path)
    assert metric.interior_hole_pixels == 0 and metric.passed
    filled = Image.new("RGBA", (64, 96))
    ImageDraw.Draw(filled).rectangle((12, 16, 51, 95), fill="blue")
    reference = workspace / "filled.png"
    filled.save(reference)
    holed, = inspect_pose_renders([path], pose_names=["neutral"], reference_image_path=reference)
    assert holed.interior_hole_pixels == 25 * 41
    assert "interior_hole_ratio above maximum" in holed.failures


def test_reference_margin_keeps_painted_background_out_of_content(workspace):
    # An opaque illustration with a transparent motion margin: the alpha is
    # just the canvas rectangle, so the light background painted inside it is
    # still a legitimate gap, not artwork.
    reference = Image.new("RGBA", (64, 96))
    draw = ImageDraw.Draw(reference)
    draw.rectangle((4, 4, 59, 91), fill="white")
    draw.rectangle((12, 16, 51, 79), fill="blue")
    draw.rectangle((20, 30, 44, 70), fill="white")
    ref_path = workspace / "margin_reference.png"
    reference.save(ref_path)
    frame = Image.new("RGBA", (64, 96))
    draw = ImageDraw.Draw(frame)
    draw.rectangle((12, 16, 51, 79), fill="blue")
    draw.rectangle((20, 30, 44, 70), fill=(0, 0, 0, 0))
    path = workspace / "cutout.png"
    frame.save(path)
    metric, = inspect_pose_renders([path], pose_names=["neutral"], reference_image_path=ref_path)
    assert metric.interior_hole_pixels == 0 and metric.passed


def test_unnamed_first_pose(workspace):
    smile = pose(workspace, "smile")
    metric, = inspect_pose_renders([smile], reference_image_path=smile)
    assert metric.pose_name == "smile" and metric.neutral_mae == 0
    with pytest.raises(FileNotFoundError):
        inspect_pose_renders([smile], reference_image_path=workspace / "missing.png")


@pytest.mark.parametrize("deleted,absolute", [(False, False), (True, False), (True, True)])
def test_postprocess_heatmap(workspace, deleted, absolute):
    post = workspace / "postprocess_report.json"
    heatmap = pose(workspace, "heatmap")
    path = str(heatmap.resolve()) if absolute else heatmap.name
    post.write_text(json.dumps({"mae_after": 1.25, "heatmap_after_path": path}),
                    encoding="utf-8")
    if deleted:
        heatmap.unlink()
    out = workspace / "qa"
    report = run_qa_loop(out, render_paths=[pose(workspace)], postprocess_report_path=post)
    assert report.passed and report.postprocess_mae_after == 1.25
    assert QAReport.model_validate_json((out / "qa_report.json").read_bytes()) == report
    html = (out / "qa_report.html").read_text(encoding="utf-8")
    assert "Postprocess MAE: 1.25" in html
    assert "Visual review: disabled" in html and "Final score: N/A" in html
    legacy = report.model_dump(exclude={"use_visual_review", "min_visual_score", "allow_export_warnings"})
    old = QAReport.model_validate(legacy)
    assert old.use_visual_review is None and old.min_visual_score is None
    assert old.allow_export_warnings is None
    assert ('alt="Heatmap" src="data:image/png;base64,' in html) == (not deleted)
    assert ('alt="Heatmap"' in html) == (not deleted)


@pytest.mark.parametrize("box", [(0, 8, 40, 80), (10, 0, 40, 80), (20, 8, 63, 80)])
def test_edges(workspace, box):
    m, = inspect_pose_renders([pose(workspace, box=box)])
    assert not m.passed and m.border_clip_ratio > .15 and m.interior_hole_pixels == 0


def test_blanks_damage_and_html(workspace):
    path = workspace / "broken.png"
    path.write_bytes(b"broken")
    blue = pose(workspace, "solid", (0, 0, 63, 95))
    opaque = Image.new("RGB", (64, 96), "red")
    ImageDraw.Draw(opaque).rectangle((0, 20, 63, 60), fill="green")
    opaque.save(workspace / "rgb.png")
    report = run_qa_loop(workspace, render_paths=[path, blue, workspace / "rgb.png", pose(workspace, box=None)],
                         pose_names=['<script>"&', "blue", "rgb", "empty"])
    bad, solid, rgb, empty = report.rounds[0].pose_metrics
    assert not bad.passed and "PNG" in bad.failures[0]
    assert solid.opaque_frame and not solid.passed
    assert rgb.passed and rgb.opaque_frame and rgb.border_clip_ratio == 0
    assert empty.alpha_ratio == 0 and not empty.passed
    html = Path(report.html_report_path).read_text(encoding="utf-8")
    assert '&lt;script&gt;&quot;&amp;' in html and "<script>" not in html
    assert 'src="qa_contact_sheet.png"' in html and "https://" not in html
    assert QAReport.model_validate_json((workspace / "qa_report.json").read_bytes()) == report


def test_grid_and_export(workspace):
    grid = Image.new("RGBA", (192, 288))
    with Image.open(pose(workspace)) as frame:
        for i in range(9):
            if i != 5:
                grid.paste(frame, (64*(i % 3), 96*(i // 3)))
        path = workspace / "grid.png"
        grid.save(path)
        metrics = inspect_pose_renders([path], pose_names=list("abcdefghi"))
        assert [m.pose_name for m in metrics if not m.passed] == ["f"]
        grid.paste(frame, (128, 96))
        grid.save(path)
    artifact = workspace / "out.psd"
    artifact.write_bytes(b"8BPS")
    export = ExportTargetReport(target="psd", output_path=str(artifact), warnings=["loss"])
    rig = RigRunReport(project_id="p1", initial_state="s", final_state="t", psd_path="in",
                       exports=[export], render_paths=[str(path)])
    rig_path = workspace / "rig.json"
    rig_path.write_text(rig.model_dump_json())
    report = run_qa_loop(workspace, rig_report_path=rig_path)
    assert report.passed and len(report.rounds[0].pose_metrics) == 9
    with Image.open(report.contact_sheet_path) as result:
        result.load()
        assert result.size == (768, 840)
    assert main(["qa", "--rig-report", str(rig_path), "--out", str(workspace),
                 "--fail-on-export-warnings"]) == 1
    export.errors.append("missing")
    failed = run_qa_loop(workspace, rig_report=rig)
    assert not failed.passed and failed.rounds[0].export_errors == ["missing"]


def test_adapter_images():
    adapter = object.__new__(gemini_client.GoogleGenAIAdapter)
    adapter.max_retries = 0
    payloads = []

    def create(**kwargs):
        payloads.append(kwargs["input"])
        return SimpleNamespace(output_text='{"passed":true,"score":8,"summary":"ok"}')

    adapter.client = SimpleNamespace(interactions=SimpleNamespace(create=create))
    for images in (b"a", bytearray(b"a"), [b"a", b"b"], (b"a", b"b")):
        assert adapter.plan_json("model", "prompt", images, VisualReviewResult).passed
    assert payloads[0] == payloads[1] and payloads[2] == payloads[3]
    assert [base64.b64decode(b["data"]) for b in payloads[2][:-1]] == [b"a", b"b"]
    assert payloads[0] == [payloads[2][0], {"type": "text", "text": "prompt"}]
    with pytest.raises(ValueError):
        adapter.plan_json("model", "prompt", [], VisualReviewResult)
    with pytest.raises(ValidationError):
        VisualReviewResult(passed=True, score=11, summary="invalid")
    with pytest.raises(ValidationError):
        VisualReviewResult(passed=True, score=8, summary="invalid", extra=True)
    with pytest.raises(ValidationError):
        QAConfig(max_repair_rounds=6)


def plan(record):
    return [EditStep(operation="rig_deform", request={"x": record.round_index})]


class Reviewer:
    def __init__(self, *scores):
        self.scores = iter(scores)
        self.requests = []

    def plan_json(self, model, prompt, images, schema):
        self.requests.append((model, prompt, images))
        assert schema is VisualReviewResult
        return schema(passed=True, score=next(self.scores), summary="review",
                      proposed_edits=[EditStep(operation="rig_deform", request={"x": 1})])


def test_visual_threshold(workspace):
    good = pose(workspace)
    reviewer = Reviewer(7.49, 7.5)
    options = dict(render_paths=[good], reference_image_path=good, nine_view_sheet_path=good,
                   config=QAConfig(use_visual_review=True), gemini_client=reviewer)
    assert not run_qa_loop(workspace, **options).passed
    assert run_qa_loop(workspace, **options).passed
    model, prompt, images = reviewer.requests[0]
    assert model == "gemini-4-neon" and "alpha_ratio" in prompt and "export_warnings" in prompt
    assert "7-8.9" in prompt and "repair round" in prompt
    assert len(images) == 3 and all(data.startswith(b"\x89PNG") for data in images)


def operations(service):
    return [op for op, req in service.calls]


@pytest.mark.parametrize("failure", [None, "project_export_target"])
def test_repair_publish(workspace, service, failure):
    service.png = pose(workspace).read_bytes()
    service.failure = failure
    save = workspace / "project.psd2live"
    with service.client() as client:
        report = run_qa_loop(workspace, render_paths=[pose(workspace, "bad", hole=10)],
                             mcp_client=client, repair_planner=plan, reexport_targets=["moc3"],
                             save_project_path=save)
    assert report.passed == (failure is None)
    first, second = report.rounds
    assert not first.passed and all(m.passed for m in second.pose_metrics)
    assert second.applied_edits == plan(first) and save.exists()
    assert operations(service)[-2:] == ["project_save_as", "project_export_target"]
    assert bool(second.export_errors) == bool(failure)
    assert (workspace / "renders/qa_round_02/poses_01.png").is_file()
    if not failure:
        assert (workspace / "exports/moc3/model.moc3").is_file()


@pytest.mark.parametrize("targets", [["moc3"], []])
def test_stale_export_errors(workspace, service, targets):
    good = pose(workspace)
    service.png = good.read_bytes()
    export = ExportTargetReport(target="moc3", output_path="out", errors=["old error"])
    reviewer = Reviewer(9, 9, 9)
    rig = RigRunReport(project_id="p1", initial_state="s", final_state="t", psd_path="in",
                       exports=[export], render_paths=[str(good)] * 9)
    with service.client() as client:
        report = run_qa_loop(workspace, rig_report=rig, mcp_client=client, repair_planner=plan,
                             reexport_targets=targets, config=QAConfig(use_visual_review=True),
                             gemini_client=reviewer)
    assert "old error" in reviewer.requests[0][1]
    assert ("old error" in reviewer.requests[1][1]) == (not targets)
    assert report.rounds[0].export_errors == ["old error"]
    assert report.passed == bool(targets)
    assert report.rounds_executed == (2 if targets else 3)
    assert operations(service).count("workspace_apply_edits") == (1 if targets else 2)
    assert operations(service).count("project_export_target") == len(targets)
    assert report.rounds[-1].export_errors == ([] if targets else ["old error"])


def test_bounds_and_no_op(workspace, service):
    good = pose(workspace)
    bad = pose(workspace, "bad", hole=8)
    service.png = bad.read_bytes()
    with service.client() as client:
        assert run_qa_loop(workspace, render_paths=[good], mcp_client=client, repair_planner=plan).passed
        assert not run_qa_loop(workspace, mcp_client=client).passed
        assert not run_qa_loop(workspace, render_paths=[bad], mcp_client=client).passed
        assert not service.calls
        report = run_qa_loop(workspace, render_paths=[bad]*9, mcp_client=client, repair_planner=plan)
    assert report.rounds_executed == 3 and not report.passed
    assert operations(service).count("workspace_apply_edits") == 2
    assert [r["summary"] for op, r in service.calls if op == "history_checkpoint"] == [
        "pre-qa-repair-1", "pre-qa-repair-2"]
    assert "history_checkout" not in operations(service)


@pytest.mark.parametrize("preview,reject", [(True, False), (False, False), (False, True)])
def test_rollback(workspace, service, preview, reject):
    service.violations = preview
    service.reject_checkout = reject
    service.failure = None if preview else "workspace_apply_edits"
    with service.client() as client:
        report = run_qa_loop(workspace, render_paths=[pose(workspace, hole=10)],
                             mcp_client=client, repair_planner=plan)
    first, record = report.rounds
    assert report.rounds_executed == 2 and first.round_index == 1
    assert first.checkpoint_id is None and not first.applied_edits
    assert not first.rolled_back and first.rollback_reason is None
    assert record.round_index == 2 and record.checkpoint_id == "node-7"
    assert record.applied_edits == plan(first) and not record.hard_metrics_passed and not record.passed
    assert not report.passed and record.rolled_back != reject
    assert record.rollback_reason and ("rollback failed" in record.rollback_reason) == reject
    assert operations(service)[-1] == "history_checkout"
    assert ("workspace_apply_edits" in operations(service)) != preview


@pytest.mark.parametrize("visual", [True, False])
def test_regression(workspace, service, visual):
    good = pose(workspace, hole=0 if visual else 6)
    service.png = good.read_bytes() if visual else pose(workspace, "worse", hole=12).read_bytes()
    with service.client() as client:
        report = run_qa_loop(workspace, render_paths=[good]*9, mcp_client=client,
                             config=QAConfig(use_visual_review=visual), gemini_client=Reviewer(7, 6),
                             repair_planner=None if visual else plan, reexport_targets=["psd"])
    assert not report.passed and report.rounds_executed == 2
    assert report.rounds[-1].rolled_back and "Regression" in report.rounds[-1].rollback_reason
    assert operations(service)[-1] == "history_checkout"
    assert report.final_score == (7 if visual else None)
    saved = QAReport.model_validate_json((workspace / "qa_report.json").read_bytes())
    assert saved.use_visual_review is visual and saved.min_visual_score == 7.5
    if visual:
        assert "Visual review: enabled | Minimum score: 7.5 | Final score: 7.0" in (
            workspace / "qa_report.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("command", ["qa", "rig"])
def test_cli_reviewer_model(workspace, psd, service, monkeypatch, command):
    good = pose(workspace)
    service.png = good.read_bytes()
    reviewer = Reviewer(9)
    monkeypatch.setenv("GEMINI_PLANNER_MODEL", "test-reviewer")
    monkeypatch.setattr("wt_live2d.qa.qa_loop.GoogleGenAIAdapter", lambda: reviewer)
    args = (["qa", "--renders", str(good), "--visual-review"] if command == "qa" else
            ["rig", "--psd", str(psd), "--qa-visual-review"])
    assert main([*args, "--out", str(workspace)]) == 0
    assert [request[0] for request in reviewer.requests] == ["test-reviewer"]


def test_cli(workspace, psd, service, capsys):
    good = pose(workspace)
    service.png = good.read_bytes()
    out = ["--out", str(workspace)]
    assert main(["qa", *out, "--renders", str(good)]) == 0
    assert json.loads(capsys.readouterr().out)["passed"]
    assert main(["qa", *out]) == 1
    assert not json.loads(capsys.readouterr().out)["rounds"][0]["hard_metrics_passed"]
    assert main(["run", "--image", str(good), *out, "--qa"]) == 1
    rig = ["rig", "--psd", str(psd), *out, "--qa"]
    assert main([*rig, "--no-render"]) == 1
    assert not service.calls
    assert main(rig) == 0
    assert (workspace / "qa_report.html").is_file()


def test_four_stages(workspace, service, monkeypatch):
    source = pose(workspace)
    service.png = source.read_bytes()
    monkeypatch.setattr(gemini_client, "GoogleGenAIAdapter", OfflineClient)
    assert main(["run", "--image", str(source), "--out", str(workspace), "--rig", "--qa"]) == 0
    report = QAReport.model_validate_json((workspace / "qa_report.json").read_bytes())
    assert report.passed and report.postprocess_mae_after is not None
    assert report.rounds[0].pose_metrics[0].neutral_mae == 0
    assert service.methods.count("initialize") == 1


def test_four_stages_visual_repair(workspace, service, monkeypatch):
    monkeypatch.setenv("GEMINI_PLANNER_MODEL", "pipeline-reviewer")
    source = pose(workspace)
    service.png = source.read_bytes()
    reviewer = Reviewer(7, 9)
    offline = OfflineClient()
    offline.plan_json = reviewer.plan_json
    monkeypatch.setattr(gemini_client, "GoogleGenAIAdapter", lambda: offline)
    assert main(["run", "--image", str(source), "--out", str(workspace),
                 "--rig", "--qa-visual-review"]) == 0
    report = QAReport.model_validate_json((workspace / "qa_report.json").read_bytes())
    rig = RigRunReport.model_validate_json((workspace / "rig_report.json").read_bytes())
    assert report.passed and report.rounds_executed == 2 and report.final_score == 9
    assert [request[0] for request in reviewer.requests] == ["pipeline-reviewer"] * 2
    assert rig.render_paths == report.rounds[-1].render_paths and rig.final_state == service.state
    assert service.methods.count("initialize") == 1
    assert operations(service).count("view_render_poses") == 2
    assert operations(service).count("project_save_as") == 2
    assert operations(service).count("project_export_target") == 4
    assert operations(service).count("workspace_apply_edits") == 1
    assert "history_checkout" not in operations(service)


@pytest.mark.parametrize("kind", ["count", "mae", "score_boundary"])
def test_regression_criteria(workspace, service, kind):
    reference = pose(workspace, "reference")
    initial = pose(workspace, "initial", color="red" if kind == "mae" else "blue")
    updated = pose(workspace, "updated", hole=9 if kind == "count" else 0,
                   color="yellow" if kind == "mae" else "blue")
    service.png = updated.read_bytes()
    with service.client() as client:
        report = run_qa_loop(workspace, render_paths=[initial]*9, mcp_client=client,
                             config=QAConfig(use_visual_review=True, max_repair_rounds=1),
                             reference_image_path=reference, gemini_client=Reviewer(7.4, 7.3))
    assert report.rounds_executed == 2 and not report.passed
    expected = kind != "score_boundary"
    assert report.rounds[-1].rolled_back == expected
    assert operations(service).count("history_checkout") == int(expected)
    if kind == "mae":
        assert "MAE" in report.rounds[-1].rollback_reason
    if kind == "count":
        assert "more failed poses" in report.rounds[-1].rollback_reason


@pytest.mark.parametrize("failure", ["preview", "workspace_apply_edits", "view_render_poses"])
def test_accepted_then_failed(workspace, service, monkeypatch, failure):
    good = pose(workspace)
    service.png = good.read_bytes()
    rig = RigRunReport(project_id="p1", initial_state="s", final_state="t", psd_path="in",
                       render_paths=[str(good)] * 9)
    execute = service.execute

    def distinct_checkpoints(op, req):
        data = execute(op, req)
        if op == "history_checkpoint":
            data["history_node_id"] = req["summary"]
        return data

    def repair(record):
        if record.round_index == 2:
            service.violations = failure == "preview"
            service.failure = failure
        return plan(record)

    monkeypatch.setattr(service, "execute", distinct_checkpoints)
    with service.client() as client:
        report = run_qa_loop(workspace, rig_report=rig, mcp_client=client, repair_planner=repair,
                             config=QAConfig(use_visual_review=True), gemini_client=Reviewer(6, 7),
                             reexport_targets=["moc3"])
    first, accepted, failed = report.rounds
    assert report.rounds_executed == 3 and not report.passed and report.final_score == 7
    assert accepted.round_index == 2 and accepted.checkpoint_id == "pre-qa-repair-1"
    assert accepted.applied_edits == plan(first) and not accepted.rolled_back
    assert accepted.rollback_reason is None and rig.render_paths == accepted.render_paths
    assert failed.round_index == 3 and failed.checkpoint_id == "pre-qa-repair-2"
    assert failed.applied_edits == plan(accepted) and failed.rolled_back and failed.rollback_reason
    assert not failed.passed and not failed.hard_metrics_passed
    assert operations(service)[-2:] == ["history_checkout", "project_export_target"]
    assert service.calls[-2][1]["node_id"] == failed.checkpoint_id
    assert (workspace / "exports/moc3/model.moc3").is_file()


def test_review_error_survives_failed_checkout(workspace, service):
    good = pose(workspace)
    service.png = good.read_bytes()
    service.reject_checkout = True
    error = ValueError("candidate review failed")

    class BrokenReviewer(Reviewer):
        def plan_json(self, *args, **kwargs):
            if self.requests:
                raise error
            return super().plan_json(*args, **kwargs)

    with service.client() as client, pytest.raises(ValueError) as caught:
        run_qa_loop(workspace, render_paths=[good] * 9, mcp_client=client,
                    config=QAConfig(use_visual_review=True), gemini_client=BrokenReviewer(6))
    assert caught.value is error and operations(service)[-1] == "history_checkout"
    assert any("history_checkout" in note for note in error.__notes__)


def test_accepted_then_regressed(workspace, service):
    good = pose(workspace)
    service.png = good.read_bytes()
    with service.client() as client:
        report = run_qa_loop(workspace, render_paths=[good]*9, mcp_client=client,
                             config=QAConfig(use_visual_review=True), gemini_client=Reviewer(6, 7, 5),
                             reexport_targets=["moc3"])
    assert report.rounds_executed == 3 and report.final_score == 7
    assert report.rounds[-1].rolled_back and not report.passed
    assert operations(service)[-2:] == ["history_checkout", "project_export_target"]


@pytest.mark.parametrize("explicit", [False, True])
def test_rig_qa_companions(workspace, psd, service, monkeypatch, explicit):
    from wt_live2d.orchestrator import pipeline

    service.png = pose(workspace).read_bytes()
    folder = Path(psd).resolve().parent
    ref, report = folder / "model_reference.png", folder / "postprocess_report.json"
    ref.write_bytes(service.png)
    report.write_text("{}", encoding="utf-8")
    args = ["rig", "--psd", str(psd), "--out", str(workspace / "out"), "--qa"]
    if explicit:
        ref, report = workspace / "pose.png", workspace / "override.json"
        report.write_text("{}", encoding="utf-8")
        args.extend(["--reference", str(ref), "--postprocess-report", str(report)])
    captured = {}

    def capture(root, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(passed=True)

    monkeypatch.setattr(pipeline, "run_qa_stage", capture)
    assert main(args) == 0
    assert Path(captured["reference_image_path"]) == ref
    assert Path(captured["postprocess_report_path"]) == report


@pytest.mark.parametrize("limit,gate", [(.005, "interior_hole_ratio"), (.2, "motion_hole_tear")])
def test_motion_cavity_clusters(workspace, limit, gate):
    def frame(name, gaps):
        image = Image.new("RGBA", (512, 512))
        image.paste("blue", (40, 40, 472, 472))
        for box in gaps:
            image.paste((0, 0, 0, 0), box)
        path = workspace / f"{name}.png"
        image.save(path)
        return path

    gap = (100, 100, 130, 200)
    paths = [
        frame("neutral", [gap]),
        frame("slide10", [(110, 100, 140, 200)]),
        frame("slide20", [(120, 100, 150, 200)]),
        frame("new", [gap, (300, 300, 330, 400)]),
        frame("expand", [(100, 100, 160, 200)]),
        frame("split", [(80, 100, 110, 200), (120, 100, 150, 200)]),
    ]
    cfg = QAConfig(max_interior_hole_ratio=limit, max_motion_hole_increase_ratio=.002)
    metrics = inspect_pose_renders(paths, pose_names=[p.stem for p in paths],
                                   reference_image_path=paths[0], config=cfg)
    assert [m.interior_hole_pixels for m in metrics] == [0, 0, 0, 3000, 3000, 3000]
    assert all(m.passed for m in metrics[:3])
    for metric in metrics[3:]:
        assert not metric.passed and any(f.startswith(gate) for f in metric.failures)
