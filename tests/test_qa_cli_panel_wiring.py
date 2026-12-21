import re
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from wt_live2d import cli
from wt_live2d.panel import jobs
from wt_live2d.qa import qa_loop as loop
from wt_live2d.schema.qa import QAConfig
from wt_live2d.schema.rig import RigRunReport
from wt_live2d.schema.split import SplitPlan


def pose(path, color="red"):
    image = Image.new("RGBA", (96, 96))
    ImageDraw.Draw(image).rectangle((20, 20, 75, 75), fill=color)
    image.save(path)
    return str(path)


def review(score):
    return dict(passed=score >= 8, score=score, summary="test")


@pytest.mark.parametrize("size,expected,regress", [(512, 1024, False), (3072, 2048, True)])
def test_repair_face_evidence_and_rollback(tmp_path, monkeypatch, size, expected, regress):
    names = [p.name for p in loop.DEFAULT_QA_POSES]
    viewport = [0, 0, 96, 96]
    source = pose(tmp_path / "source.png")
    rig = RigRunReport(project_id="p", initial_state="a", final_state="a", psd_path="model.psd",
                       regions={"face": [16, 16, 80, 80], "eye": [25, 30, 65, 40], "mouth": [37, 55, 57, 65]},
                       render_paths=[pose(tmp_path / f"{n}.png") for n in names],
                       face_viewport=viewport, face_render_paths=[source] * len(names))
    mcp = Mock(project_id="p", state="b")
    mcp.checkpoint.side_effect = ["first", "second"]
    client = Mock()
    client.plan_json.side_effect = [review(5), review(6), review(4)] if regress else [review(5), review(9)]
    rendered = []
    details = []
    inspect_details = loop.inspect_details

    def render(client, config, root, *, viewport_rect=None, filename_prefix="poses"):
        root.mkdir(exist_ok=True, parents=True)
        if viewport_rect is None:
            assert config.pose_target_long_edge == size
            return [pose(root / f"{n}.png", "red" if n == "neutral" else "yellow") for n in names]
        assert filename_prefix == "face_poses" and viewport_rect == tuple(viewport)
        assert config.pose_target_long_edge == expected
        color = "blue" if rendered else "green"
        paths = [pose(root / f"{filename_prefix}_{n}.png", "red" if n == "neutral" else color) for n in names]
        rendered.append(paths)
        return paths

    def inspect(metrics, regions, reference, sheet, **kwargs):
        assert kwargs["closeup_viewport"] == viewport
        inspect_details(metrics, regions, reference, sheet, **kwargs)
        assert sheet.exists(), (metrics[0].region_change, metrics[0].failures, regions)
        details.append((kwargs["closeup_paths"], sheet.read_bytes()))

    monkeypatch.setattr(loop, "render_qa_poses", render)
    monkeypatch.setattr(loop, "inspect_details", inspect)
    cfg = QAConfig(max_repair_rounds=2 if regress else 1, use_visual_review=True,
                   review_include_audit_sheets=True, pose_target_long_edge=size)
    result = loop.run_qa_loop(tmp_path, config=cfg, rig_report=rig, reference_image_path=source,
                              mcp_client=mcp, gemini_client=client,
                              repair_planner=lambda _: [dict(operation="set", request={})])
    assert result.passed is (not regress), [(m.pose_name, m.failures) for m in result.rounds[-1].pose_metrics]
    assert details[0][0] == [source] * len(names)
    assert details[1][0] == rendered[0] == rig.face_render_paths
    assert rig.face_viewport == viewport
    assert client.plan_json.call_count == (3 if regress else 2)
    for call in client.plan_json.call_args_list:
        _, prompt, images, _ = call.args
        assert len(images) == 4
        assert prompt.index("facial detail closeup sheet") < prompt.index("edge and halo audit 400%")
    assert client.plan_json.call_args_list[0].args[2][-2] != client.plan_json.call_args_list[1].args[2][-2]
    if regress:
        mcp.rollback.assert_called_once_with("second")
        assert details[2][0] == rendered[1]
        assert details[2][1] != details[1][1]
        assert details[-1] == details[1]
        assert (tmp_path / "qa_detail_sheet.png").read_bytes() == details[1][1]


def test_missing_regions_exclude_old_detail_sheet(tmp_path):
    source = pose(tmp_path / "source.png")
    pose(tmp_path / "qa_detail_sheet.png", "blue")
    rig = RigRunReport(project_id="p", initial_state="a", final_state="a", psd_path="model.psd",
                       regions={"face": [16, 16, 80, 80]}, render_paths=[source] * len(loop.DEFAULT_QA_POSES))
    client = Mock()
    client.plan_json.return_value = review(9)
    loop.run_qa_loop(tmp_path, config=QAConfig(use_visual_review=True, review_include_audit_sheets=True),
                     rig_report=rig, reference_image_path=source, gemini_client=client)
    _, prompt, payload, _ = client.plan_json.call_args.args
    assert len(payload) == 3
    assert "facial detail closeup sheet" not in prompt
    assert "edge and halo audit 400%" in prompt


@pytest.mark.parametrize("viewport", [[0, 0, 96, 96], [0, 0, 96]])
def test_no_closeup_fallback(tmp_path, monkeypatch, viewport):
    source = pose(tmp_path / "source.png")
    paths = [source] * len(loop.DEFAULT_QA_POSES)
    rig = RigRunReport(project_id="p", initial_state="a", final_state="a", psd_path="model.psd",
                       render_paths=paths, face_viewport=viewport, face_render_paths=paths)
    mcp = Mock(project_id="p", state="b")
    mcp.checkpoint.return_value = "cp"
    client = Mock()
    client.plan_json.side_effect = [review(5), review(9)]

    def render(*args, viewport_rect=None, filename_prefix="poses"):
        assert viewport_rect is None
        return paths

    monkeypatch.setattr(loop, "render_qa_poses", (lambda *_: paths) if len(viewport) == 4 else render)
    report = loop.run_qa_loop(tmp_path, config=QAConfig(use_visual_review=True), rig_report=rig,
                              mcp_client=mcp, gemini_client=client,
                              repair_planner=lambda _: [dict(operation="set", request={})])
    assert report.passed and report.rounds_executed == 2
    assert rig.face_render_paths == [] and rig.face_viewport == []


def test_optional_evidence(tmp_path):
    client = Mock()
    client.plan_json.return_value = review(9)
    images = [pose(tmp_path / f"{i}.png", color) for i, color in enumerate(["red", "green", "blue"])]
    for detail, edge, count in [(None, None, 3), (tmp_path / "missing", images[2], 4),
                                (images[1], images[2], 5)]:
        loop.review_renders_with_gemini(client, contact_sheet_path=images[0], pose_metrics=[],
                                        reference_image_path=images[0], nine_view_sheet_path=images[0],
                                        detail_sheet_path=detail, edge_sheet_path=edge)
        _, prompt, payload, _ = client.plan_json.call_args.args
        assert len(payload) == count
        assert ("facial detail closeup sheet" in prompt) == (count == 5)
        assert ("edge and halo audit 400%" in prompt) == (count >= 4)


RIG = dict(back_hair_mode="CLASSIC", head_strength=1.1, body_strength=0.4,
           mouth_outline=False, render_face_closeup=False)
QA = dict(bypass_gates=["a", "b", "c"], bypass_reason="manual", review_include_audit_sheets=True)


def check(config, expected):
    assert config.model_dump(include=set(expected)) == expected


@pytest.mark.parametrize("action,target", [("rig", "run_rig_stage"), ("run", "run_end_to_end_pipeline"),
                                           ("qa", "run_qa_stage")])
def test_cli_options(monkeypatch, tmp_path, action, target):
    stage = Mock(return_value=Mock(exports=[], passed=True, mae_before=1, mae_after=0))
    monkeypatch.setattr(cli, target, stage)
    monkeypatch.setenv("PSD2LIVE_MCP_TOKEN", "test")
    args = [action, "--out", str(tmp_path), "--max-motion-hole-delta", ".1", "--max-stray-specks", "13",
            "--max-bilateral-asymmetry", "3", "--bypass-gate", " a, ,b,", "--bypass-gate", "c",
            "--bypass-reason", "manual", "--review-include-audit-sheets"]
    if action != "qa":
        args += ["--psd", "model.psd"] if action == "rig" else ["--image", "source.png", "--rig"]
        args += ["--package-vts", "--vts-mode", "mouse", "--vts-pack-zip", "--vts-name", "Demo"]
        args += ["--qa", "--back-hair-mode", "CLASSIC", "--no-face-closeup", "--no-mouth-outline",
                 "--head-strength", "1.1", "--body-strength", ".4"]
    assert cli.main(args) == 0
    options = stage.call_args.kwargs
    if action != "qa":
        assert options["package_vts"] and options["vts_pack_zip"]
        assert options["vts_name"] == "Demo" and options["vts_mode"] == "mouse"
    if action != "qa":
        check(options["rig_config" if action == "run" else "config"], RIG)
    check(options["config" if action == "qa" else "qa_config"],
          dict(**QA, max_motion_hole_increase_ratio=.1, max_stray_speck_pixels=13,
               max_bilateral_asymmetry_ratio=3))


@pytest.mark.parametrize("flag,value,error", [("--bypass-gate", "a", "bypass_reason"),
                                               ("--max-stray-specks", "-1", "max_stray_speck_pixels"),
                                               ("--max-motion-hole-delta", "2", "max_motion_hole"),
                                               ("--max-bilateral-asymmetry", ".5", "max_bilateral")])
def test_cli_invalid(tmp_path, capsys, flag, value, error):
    assert cli.main(["qa", "--out", str(tmp_path), flag, value]) != 0
    assert error in capsys.readouterr().err


def execute(root, action, options):
    state = Mock()
    with ExitStack() as stack:
        return jobs.PanelState._execute(state, root, action, jobs.Options(**options),
                                        jobs.PanelRuntimeConfig(), stack, Mock())


def test_split_cli_panel(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    plan.write_bytes(b"{}")
    pose(tmp_path / "source.png")
    monkeypatch.setattr(SplitPlan, "model_validate_json", Mock(return_value=Mock(layers_front_to_back=[])))
    stage = Mock(return_value=Mock(failed_layers=[], generated_layers=[], skipped_cached_layers=[]))
    monkeypatch.setattr(cli, "run_split_stage", stage)
    monkeypatch.setattr(jobs.pipeline, "run_split_stage", stage)
    assert cli.main(["split", "--out", str(tmp_path), "--image", "source.png", "--plan", str(plan),
                     "--backend", "seethrough", "--seethrough-head-pass"]) == 0
    execute(tmp_path, "split", dict(backend="seethrough", seethrough_head_pass=True))
    assert stage.call_count == 2
    for call in stage.call_args_list:
        assert call.kwargs["seethrough_head_pass"] is True
        assert call.kwargs["backend"] == "seethrough"


@pytest.mark.parametrize("action,target", [("rig", "run_rig_stage"), ("run", "run_end_to_end_pipeline"),
                                           ("qa", "run_qa_stage")])
def test_panel_execute(tmp_path, monkeypatch, action, target):
    pose(tmp_path / "source.png")
    (tmp_path / "model.psd").touch()
    stage = Mock(return_value=Mock(exports=[], passed=True))
    monkeypatch.setattr(jobs.pipeline, target, stage)
    execute(tmp_path, action, dict(**RIG, **QA, rig=True, qa=True, vts_package=True, vts_mode="mouse"))
    options = stage.call_args.kwargs
    if action != "qa":
        assert options["package_vts"] and options["vts_pack_zip"] and options["vts_mode"] == "mouse"
    if action != "qa":
        check(options["rig_config" if action == "run" else "config"], RIG)
    check(options["config" if action == "qa" else "qa_config"], QA)


def test_panel_defaults_and_bounds():
    default = jobs.Options()
    assert not default.seethrough_head_pass
    check(default, dict(back_hair_mode="SIMULATION", head_strength=.52, body_strength=.53,
                        render_face_closeup=True, mouth_outline=True))
    check(jobs.qa_config(default, "model"), dict(bypass_gates=[], bypass_reason=None,
                                                 review_include_audit_sheets=False))
    for bad in [dict(head_strength=1.51), dict(body_strength=-.1), dict(back_hair_mode="invalid")]:
        with pytest.raises(ValidationError):
            jobs.Options(**bad)
    with pytest.raises(ValidationError, match="bypass_reason"):
        jobs.qa_config(jobs.Options(bypass_gates=["a"]), "model")


def test_panel_static():
    static = Path(jobs.__file__).parent / "static"
    html = (static / "index.html").read_text("utf8")
    js = (static / "app.js").read_text("utf8")
    assert not re.search(r"<style\b|\s(?:style|on\w+)\s*=|<script\b(?![^>]*\bsrc=)", html, re.I)
    for field in [*RIG, *QA, "seethrough_head_pass", "vts_package"]:
        assert html.count(f'name="{field}"') == 1
    for field in ["mouth_outline", "render_face_closeup"]:
        assert re.search(f'name="{field}"[^>]*checked', html)
    assert "action !== 'split' || controls.backend.value !== 'seethrough'" in js
    for key in ("vtsBox", "vtsMode", "vtsName", "packVts", "vtsZip", "vtsStatus", "vtsPreview", "moc3Status"):
        assert html.count(f'id="{key}"') == 1
    for item in ["package-vts", "moc3_info", "vts_package", "pre_rig_cyan.png", "pre_rig_exposure.png", "qa_edge_sheet.png", "p99_max_channel_diff",
                 "pct_pixels_le8", "motion_hole_delta", "stray_speck_pixels", "bypassed_gates",
                 "bypass_reason", "动态撕裂Δ", "浮尘(px)", "已绕过", "400% 双底边缘审计"]:
        assert item in js
