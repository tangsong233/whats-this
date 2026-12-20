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
        "workspace_overview", "project_import_psd", "workspace_inspect", "workspace_overview",
        "workspace_inspect", "rig_generate", "history_checkpoint", "material_import",
        "reference_place_grid", "model_apply_preset", "model_apply_preset",
        "workspace_preview_edits", "workspace_apply_edits", "workspace_overview",
        "view_render_poses", "project_save_as", "project_export_target", "project_export_target",
    ]
    req = dict(service.calls)
    assert req["project_import_psd"]["discard_unsaved"] is False
    assert req["project_import_psd"]["path"] == str(psd.resolve())
    assert req["project_import_psd"]["modifiers"] == "recommended"
    assert req["project_import_psd"]["state"] == "opaque:0"
    assert req["project_import_psd"]["project_id"] == "p1"
    assert req["rig_generate"]["state"] == report.initial_state
    assert req["history_checkpoint"]["summary"] == "pre-auto-rig"
    assert req["material_import"]["paths"] == [str(sheet.resolve())]
    grid = req["reference_place_grid"]
    assert grid["rows"] == grid["columns"] == 3 and grid["material_id"] == "sheet"
    assert (grid["x_parameter"], grid["y_parameter"]) == ("ParamAngleX", "ParamAngleY")
    assert grid["x_values"] == [-30, 0, 30] and grid["y_values"] == [20, 0, -20]
    assert grid["id_prefix"] == "wtref"
    assert [r["preset"] for op, r in service.calls if op == "model_apply_preset"] == config.simulation_presets
    assert req["workspace_apply_edits"]["summary"] == "wt-live2d auto-rig edits"
    render = req["view_render_poses"]
    assert "canvas_rect" not in render
    assert render["viewport"] == {"mode": "canvas_rect", "left": 0, "top": 0, "width": 64, "height": 96}
    assert render["columns"] == 3 and render["target_long_edge"] == 512
    assert render["include_layer_ids"] == ["layer_a", "layer_b"]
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
        magic = {"moc3": b"MOC3", "cmo3": b"CAFF"}[item.target]
        assert Path(item.output_path).read_bytes() == magic + bytes(60)
        assert item.report_json_path == item.output_path + ".report.json"
        assert item.warnings == [
            "parameter_grid approximated for 1 object(s); e.g. mesh:1: too many axes",
            "structure dropped for 1 object(s); e.g. mesh:2: not representable",
        ] and not item.errors
        assert item.loss_summary == {
            "compiler": "3.13.2", "target": item.target, "total": 2,
            "by_handling": {"approximated": 1, "dropped": 1},
            "by_feature": {"parameter_grid": 1, "structure": 1},
        }


def test_auto_rig_splits_pose_sheet(workspace, psd, service):
    service.pose_sheet = True
    report = run_auto_rig(psd, workspace, config=RigConfig())
    assert len(report.render_paths) == len(DEFAULT_QA_POSES) == 9
    for path, color in zip(report.render_paths, service.tile_colors):
        assert Path(path).parent == workspace / "renders"
        with Image.open(path) as image:
            assert image.size == (64, 96)
            rgba = image.convert("RGBA")
            assert rgba.getpixel((0, 0)) == rgba.getpixel((32, 48)) == rgba.getpixel((63, 95)) == color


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
    losses = {"compiler": "3.13.2", "target": "moc3", "files": [], "losses": [
        {"object": "a", "feature": "parameter_grid", "handling": "approximated", "note": "x"},
        {"object": "b", "feature": "parameter_grid", "handling": "approximated", "note": "x"},
        {"object": "c", "feature": "structure", "handling": "dropped", "note": "y"},
    ]}
    path.write_text(json.dumps(losses), encoding="utf-8")
    warnings, errors, summary = parse_export_loss_report(path)
    assert warnings == [
        "parameter_grid approximated for 2 object(s); e.g. a: x",
        "structure dropped for 1 object(s); e.g. c: y",
    ]
    assert errors == [] and summary["total"] == 3 and summary["compiler"] == "3.13.2"
    assert summary["by_handling"] == {"approximated": 2, "dropped": 1}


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
    assert dict(service.calls)["project_import_psd"]["modifiers"] == "empty"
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


@pytest.mark.parametrize("fault, message", [
    ("missing", "texture.png"), ("corrupt", "verification failed"),
    ("motion", "missing.motion3.json"), ("outside", "Outside export folder"),
    ("header", "Invalid model header"), ("target", "target mismatch"),
    ("json", "verification failed"), ("moc", "Wrong Moc"),
    ("bad_count", "CurveCount mismatch"), ("physics", "VertexCount mismatch"),
    ("expression", "Invalid expression"),
])
def test_recheck_package_after_export(workspace, psd, service, fault, message):
    from wt_live2d.qa.qa_loop import run_qa_loop
    from wt_live2d.rigging.export_checks import artifact_errors

    config = RigConfig(export_targets=["moc3"])
    result = run_auto_rig(psd, workspace, config=config)
    item, = result.exports
    assert not item.errors and not artifact_errors(item)
    output = Path(item.output_path)
    texture = output.parent / "texture.png"
    entry = output.with_suffix(".model3.json")
    sidecar = Path(item.report_json_path)
    data = json.loads(entry.read_bytes())
    if fault == "missing":
        texture.unlink()
    elif fault == "corrupt":
        texture.write_bytes(b"invalid png")
    elif fault == "header":
        output.write_bytes(b"invalid model")
    elif fault == "json":
        entry.write_bytes(b"{")
    elif fault == "target":
        raw = json.loads(sidecar.read_bytes())
        raw["target"] = "cmo3"
        sidecar.write_text(json.dumps(raw), encoding="utf-8")
    else:
        refs = data["FileReferences"]
        if fault == "motion":
            refs["Motions"] = {"idle": [{"File": "missing.motion3.json"}]}
        elif fault == "bad_count":
            refs["Motions"] = {"idle": [{"File": "idle.motion3.json"}]}
            (output.parent / "idle.motion3.json").write_text(
                json.dumps({"Meta": {"CurveCount": 1}, "Curves": []}), encoding="utf-8")
        elif fault == "physics":
            refs["Physics"] = "bad.physics3.json"
            meta = dict(PhysicsSettingCount=0, TotalInputCount=0, TotalOutputCount=0, VertexCount=1)
            (output.parent / "bad.physics3.json").write_text(
                json.dumps({"Meta": meta, "PhysicsSettings": []}), encoding="utf-8")
        elif fault == "expression":
            refs["Expressions"] = [{"File": "bad.exp3.json"}]
            (output.parent / "bad.exp3.json").write_text(
                json.dumps({"Parameters": [{"Value": 1}]}), encoding="utf-8")
        elif fault == "moc":
            refs["Moc"] = "texture.png"
        else:
            refs["Textures"] = ["../escape.png"]
        entry.write_text(json.dumps(data), encoding="utf-8")
    rig_path = workspace / "rig_report.json"
    before = rig_path.read_bytes()
    qa = run_qa_loop(workspace, rig_report_path=rig_path)
    assert not qa.passed and message in str(qa.rounds[0].export_errors)
    assert rig_path.read_bytes() == before


def test_mouth_reset_export(workspace, monkeypatch):
    from wt_live2d.rigging import auto_rigger
    from wt_live2d.rigging.export_checks import normalize_new_motions

    folder = workspace / "exports" / "moc3"
    motion = folder / "talk.motion3.json"
    report = folder / "model.moc3.report.json"
    keys = [0, 0, 0, 0.3, 0.35, 0, 0.4, 0.02, 0, 0.4, 0]
    original = json.dumps(dict(Meta=dict(CurveCount=1, TotalPointCount=4, TotalSegmentCount=3),
                               Curves=[dict(Target="Parameter", Id="ParamMouthOpenY", Segments=keys)]))

    def write(*args, **kwargs):
        (folder / "model.moc3").write_bytes(b"MOC3" + bytes(60))
        Image.new("RGBA", (2, 2)).save(folder / "tex.png")
        refs = dict(Moc="model.moc3", Textures=["tex.png"], Motions={"Talk": [{"File": motion.name}]})
        (folder / "model.model3.json").write_text(json.dumps(dict(FileReferences=refs)), encoding="utf-8")
        motion.write_bytes(original.encode())
        report.write_text(json.dumps(dict(target="moc3", files=[
            "model.moc3", "model.model3.json", "tex.png", motion.name])), encoding="utf-8")
        return {}

    monkeypatch.setattr(auto_rigger, "_write", write)
    result = auto_rigger.export_target_artifact(None, workspace, "moc3")
    assert not result.errors
    fix = result.loss_summary["timing_repairs"][motion.name]
    assert fix["adjusted_keys"] == 1 and (folder / fix["backup"]).read_bytes() == original.encode()
    new = json.loads(motion.read_bytes())["Curves"][0]["Segments"]
    assert new[:6] == keys[:6] and new[7:] == keys[7:]
    assert new[6] == pytest.approx(0.39999) and new[6] < new[9]
    assert normalize_new_motions(report, {}) == {}
    motion.write_bytes(original.encode())
    assert normalize_new_motions(report, {motion: motion.stat().st_mtime_ns}) == {}
    assert motion.read_bytes() == original.encode()


@pytest.mark.parametrize("name, seq", [
    ("ParamAngleX", [0, 0, 0, 0.4, 0.02, 0, 0.4, 0]),
    ("ParamMouthOpenY", [0, 0, 0, 0.4, 0.5, 0, 0.4, 0]),
    ("ParamMouthOpenY", [0, 0, 0, 0.4, 0.02, 0, 0.3, 0]),
    ("ParamMouthOpenY", [0, 0, 0, 0.4, 0.02, 1, 0.5]),
])
def test_refuse_ambiguous_motion(name, seq):
    from wt_live2d.rigging.export_checks import _motion_counts
    before = seq.copy()
    with pytest.raises(ValueError):
        _motion_counts([dict(Target="Parameter", Id=name, Segments=seq)], "test", repair=True)
    assert seq == before


def test_export_rejects_reused_files(workspace, monkeypatch):
    from wt_live2d.rigging import auto_rigger

    folder = workspace / "exports" / "cmo3"
    folder.mkdir(parents=True)
    (folder / "model.cmo3").write_bytes(b"CAFF" + bytes(60))
    (folder / "model.cmo3.report.json").write_text(
        json.dumps({"losses": [], "warnings": ["upstream warning"]}), encoding="utf-8")
    monkeypatch.setattr(auto_rigger, "_write", lambda *a, **kw: {})
    result = auto_rigger.export_target_artifact(None, workspace, "cmo3")
    assert result.warnings == ["upstream warning"]
    assert len(result.errors) == 2 and all("stale" in e for e in result.errors)


def test_export_finds_new_sidecar(workspace, psd, service):
    folder = workspace / "exports" / "moc3"
    folder.mkdir(parents=True)
    (folder / "model.moc3.report.json").write_text("{}", encoding="utf-8")
    service.rename_export = True
    config = RigConfig(export_targets=["moc3"], render_poses=False, save_project=False)
    export, = run_auto_rig(psd, workspace, config=config).exports
    assert Path(export.output_path) == folder / "renamed.moc3"
    assert Path(export.report_json_path) == folder / "renamed.moc3.report.json"
    assert export.loss_summary["total"] == 2 and not export.errors
