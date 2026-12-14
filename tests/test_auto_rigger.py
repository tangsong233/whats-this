import json
from pathlib import Path

from PIL import Image
from psd_tools import PSDImage
import pytest

from test_psd2live_mcp import service
from test_split_pipeline import OfflineClient
from wt_live2d.cli import main
from wt_live2d.orchestrator.pipeline import run_end_to_end_pipeline
from wt_live2d.rigging.auto_rigger import DEFAULT_QA_POSES, parse_export_loss_report, run_auto_rig
from wt_live2d.rigging.psd2live_mcp import PSD2LiveRigError
from wt_live2d.schema.rig import EditStep, RigConfig, RigRunReport


@pytest.fixture
def psd(workspace):
    path = workspace / "input.psd"
    PSDImage.new("RGB", (64, 96)).save(path)
    return path


def read_report(root):
    return RigRunReport.model_validate_json((root / "rig_report.json").read_bytes())


def test_auto_rig(workspace, psd, service):
    sheet = workspace / "sheet.png"
    Image.new("RGB", (192, 288)).save(sheet)
    config = RigConfig(simulation_presets=["front_hair", "back_hair"], pose_target_long_edge=512)
    report = run_auto_rig(psd, workspace, config=config, nine_view_sheet_path=sheet,
                          extra_edits=[EditStep(operation="rig_deform", request={"x": 2})])
    assert report == read_report(workspace)
    assert report.project_id == "p1"
    assert report.workspace_quality == {"overrides": [], "skeleton": []}
    assert report.initial_state != report.final_state == service.state
    assert report.checkpoint_id == "node-7" and not report.rolled_back
    assert report.nine_view_attached and report.applied_presets == config.simulation_presets
    assert [op for op, _ in service.calls] == [
        "project_import_psd", "workspace_inspect", "workspace_overview", "rig_generate",
        "history_checkpoint", "material_import", "reference_place_grid",
        "model_apply_preset", "model_apply_preset", "workspace_preview_edits",
        "workspace_apply_edits", "view_render_poses", "project_save_as",
        "project_export_target", "project_export_target",
    ]
    req = dict(service.calls)
    assert req["project_import_psd"]["discard_unsaved"] is True
    assert req["project_import_psd"]["path"] == str(psd.resolve())
    assert req["project_import_psd"]["modifiers"] == "recommended"
    assert req["rig_generate"]["state"] == report.initial_state
    assert req["history_checkpoint"]["label"] == "pre-auto-rig"
    assert req["material_import"]["path"] == str(sheet.resolve())
    grid = req["reference_place_grid"]
    assert grid["rows"] == grid["columns"] == 3 and grid["material_id"] == "sheet"
    assert [r["preset"] for op, r in service.calls if op == "model_apply_preset"] == config.simulation_presets
    assert req["workspace_apply_edits"]["summary"] == "wt-live2d auto-rig edits"
    render = req["view_render_poses"]
    assert "canvas_rect" not in render
    assert render["viewport"] == {"mode": "canvas_rect", "left": 0, "top": 0, "width": 64, "height": 96}
    assert render["columns"] == 3 and render["target_long_edge"] == 512
    assert [pose.name for pose in DEFAULT_QA_POSES] == [
        "neutral", "angle_x_left", "angle_x_right", "angle_y_up", "angle_y_down",
        "diag_up_left", "blink", "smile_open", "angle_z_tilt",
    ]
    assert render["poses"] == [pose.parameters for pose in DEFAULT_QA_POSES]
    assert render["poses"][5] == {"ParamAngleX": -30, "ParamAngleY": 20}
    assert len(set(report.render_paths)) == 9
    for path in report.render_paths:
        assert Path(path).parent == workspace / "renders"
        assert Path(path).read_bytes() == service.png
    assert Path(report.project_file_path) == workspace / "model.psd2live"
    assert Path(report.project_file_path).is_file()
    assert [item.target for item in report.exports] == ["cmo3", "moc3"]
    for item in report.exports:
        assert Path(item.output_path).parent == workspace / "exports" / item.target
        assert Path(item.output_path).read_bytes() == item.target.encode()
        assert item.report_json_path == item.output_path + ".report.json"
        assert item.warnings == ["simplified"] and not item.errors
        assert item.loss_summary == {"removed": 2, "target": item.target}


@pytest.mark.parametrize("failure", ["model_apply_preset", "geometry", "workspace_apply_edits"])
def test_rollback(workspace, psd, service, failure):
    service.failure = failure
    service.violations = failure == "geometry"
    config = RigConfig(simulation_presets=["clothing"])
    with pytest.raises(PSD2LiveRigError) as exc:
        run_auto_rig(psd, workspace, config=config,
                     extra_edits=[EditStep(operation="rig_deform", request={})])
    report = read_report(workspace)
    assert report == exc.value.report and report.rolled_back
    assert failure in report.rollback_reason and report.final_state == service.state
    op, request = service.calls[-1]
    assert op == "history_checkout" and request["node_id"] == "node-7"
    assert not report.exports and not report.render_paths


def test_checkout_failure(workspace, psd, service):
    service.failure = "model_apply_preset"
    service.reject_checkout = True
    with pytest.raises(PSD2LiveRigError, match="rollback failed"):
        run_auto_rig(psd, workspace, config=RigConfig(simulation_presets=["clothing"]))
    report = read_report(workspace)
    assert not report.rolled_back and "history_checkout" in report.rollback_reason


def test_loss_report(workspace):
    path = workspace / "model.cmo3.report.json"
    assert "Missing" in parse_export_loss_report(path)[0][0]
    path.write_text("{", encoding="utf-8")
    assert "JSON" in parse_export_loss_report(path)[1][0]
    data = {"warnings": ["a"], "errors": [{"message": "b"}], "loss": {"count": 1}}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert parse_export_loss_report(path) == (["a"], ["b"], {"count": 1})


def test_cli(workspace, psd, service, monkeypatch, capsys):
    service.generated = True
    args = ["rig", "--out", str(workspace), "--psd", str(psd)]
    assert main(args + ["--endpoint", service.url, "--modifiers", "empty", "--no-render",
                        "--no-save-project", "--presets", "clothing,front_hair",
                        "--targets", "p2lrt"]) == 0
    report = read_report(workspace)
    assert not report.project_file_path and not report.render_paths
    assert report.applied_presets == ["clothing", "front_hair"]
    assert [e.target for e in report.exports] == ["p2lrt"]
    assert "rig_generate" not in dict(service.calls)
    assert service.calls[0][1]["modifiers"] == "empty"
    assert main(args[:-1] + [str(workspace / "missing.psd")]) == 1
    assert "missing.psd" in capsys.readouterr().err
    monkeypatch.delenv("PSD2LIVE_MCP_TOKEN")
    assert main(args) == 1
    assert "PSD2LIVE_MCP_TOKEN" in capsys.readouterr().err
    assert main(["run", "--image", "unused", "--out", str(workspace), "--rig", "--no-psd"]) == 1
    assert "--no-psd" in capsys.readouterr().err


def test_all_phases(workspace, service):
    source = workspace / "source.png"
    source.write_bytes(service.png)
    nb3 = OfflineClient()
    with service.client() as rig_client:
        post = run_end_to_end_pipeline(source, workspace, client=nb3, rig=True, nine_view=True,
                                       rig_client=rig_client, rig_config=RigConfig(export_targets=["moc3"]))
        assert rig_client.overview().data["state"] == service.state
    assert len(post.layers) == 59 and nb3.calls
    report = read_report(workspace)
    assert Path(report.psd_path) == Path(post.psd_path).resolve()
    model = PSDImage.open(report.psd_path)
    assert model.size == (64, 96)
    assert len([layer for layer in model.descendants() if not layer.is_group()]) == 59
    assert report.nine_view_attached and len(report.render_paths) == 9
    assert [e.target for e in report.exports] == ["moc3"]


def test_cli_run_rig(workspace, service, monkeypatch):
    from wt_live2d.splitters import gemini_client

    monkeypatch.setattr(gemini_client, "GoogleGenAIAdapter", OfflineClient)
    source = workspace / "portrait.png"
    source.write_bytes(service.png)
    assert main(["run", "--image", str(source), "--out", str(workspace),
                 "--rig", "--rig-targets", "cmo3,psd"]) == 0
    report = read_report(workspace)
    assert not report.nine_view_attached
    assert [item.target for item in report.exports] == ["cmo3", "psd"]


def test_export_finds_new_sidecar(workspace, psd, service):
    folder = workspace / "exports" / "moc3"
    folder.mkdir(parents=True)
    (folder / "model.moc3.report.json").write_text("{}", encoding="utf-8")
    service.rename_export = True
    config = RigConfig(export_targets=["moc3"], render_poses=False, save_project=False)
    export, = run_auto_rig(psd, workspace, config=config).exports
    assert Path(export.output_path) == folder / "renamed.moc3"
    assert Path(export.report_json_path) == folder / "renamed.moc3.report.json"
    assert export.loss_summary["removed"] == 2 and not export.errors
