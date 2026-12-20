import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from test_auto_rigger import psd
from test_psd2live_mcp import service
from test_rebuild import fixture_layers
from wt_live2d.postprocess.edge_cleaner import prune_isolated_specks, refine_edges_with_matte
from wt_live2d.postprocess.pixel_restorer import Layer
from wt_live2d.qa.detail import inspect_details
from wt_live2d.qa.metrics import inspect_pose_renders, measure_stray_specks
from wt_live2d.qa.qa_loop import run_qa_loop
from wt_live2d.rigging import auto_rigger
from wt_live2d.schema.project import LayerSpec
from wt_live2d.schema.qa import QAConfig
from wt_live2d.schema.rig import RigConfig, RigRunReport
from wt_live2d.splitters.source_parts import rebuild_parts


def test_prune_absolute_relative_and_connectivity():
    a = np.zeros((240, 240, 4), np.uint8)
    a[10:210, 10:210] = 255
    a[210, 210] = 255  # diagonal contact
    a[220, 1] = 255
    a[220:222, 10:35] = 255
    a[220, 40:56] = 255
    a[220, 60:141] = 255
    a[229, 1] = 16
    out, stats = prune_isolated_specks(a)
    assert stats == {"removed_components": 1, "removed_pixels": 1}
    assert out[220, 40, 3] == 255
    out, stats = prune_isolated_specks(a, max_area=50)
    assert stats == {"removed_components": 3, "removed_pixels": 67}
    assert not out[220:222, :60].any() and a[220, 1].all()
    assert out[210, 210].all() and out[220, 60:141].all() and out[229, 1, 3] == 16
    layer = Layer(LayerSpec(id="001_arm_l_upper", name="arm", image_path="arm.png", z_index=1), a)
    refine_edges_with_matte([layer], a.copy())
    np.testing.assert_array_equal(layer.rgba, out)


@pytest.mark.parametrize("sizes", [[], [1], [3, 2, 1], [12, 11], [500, 1]])
def test_fine_components_preserved(sizes):
    a = np.zeros((12, 500, 4), np.uint8)
    for i, size in enumerate(sizes):
        a[2*i, :size] = 255
    out, stats = prune_isolated_specks(a)
    assert stats == {"removed_components": 0, "removed_pixels": 0}
    assert not np.shares_memory(a, out)
    np.testing.assert_array_equal(out, a)


@pytest.mark.parametrize("after_refinement", [False, True])
def test_rebuild_returns_specks_to_host(monkeypatch, after_refinement):
    from wt_live2d.splitters import source_parts

    if after_refinement:
        refine = source_parts.refine_layer_edges_topology_safe

        def with_dust(tile, **kwargs):
            refined, stats = refine(tile, **kwargs)
            if tile.shape[:2] == (132, 86):  # arm bounds plus 8px padding
                refined[2, 2:5] = 255
            return refined, stats

        monkeypatch.setattr(source_parts, "refine_layer_edges_topology_safe", with_dust)

    layers, ref = fixture_layers()
    ref = np.pad(ref, ((0, 120), (0, 120), (0, 0)), constant_values=255)
    ref[74:190, 10:190] = [122, 80, 60, 255]
    for layer in layers:
        layer.rgba = np.pad(layer.rgba, ((0, 120), (0, 120), (0, 0)))
    host, arm = np.zeros_like(ref), np.zeros_like(ref)
    host[74:190, 10:120] = 255
    arm[74:190, 120:190] = 255
    for y, x, size in [(100, 20, 1), (120, 50, 4), (160, 80, 10)]:
        host[y, x:x+size] = 0
        arm[y, x:x+size] = 255
    for idx, (name, data) in enumerate([("torso_chest", host), ("arm_l_upper", arm)], 10):
        layers.append(Layer(LayerSpec(id=f"{idx:03}_{name}", name=name,
                                      image_path=name+".png", z_index=idx), data))
    result, info = rebuild_parts(layers, ref)
    parts = {l.spec.name: l.rgba for l in result}
    assert not parts["arm_l_upper"][:, :120].any()
    np.testing.assert_array_equal(parts["torso_chest"][90:180, 15:110], ref[90:180, 15:110])
    assert info["reassigned_pixels"] >= 15
    assert info["edge_defringe"]["specks_removed_components"] == 3 + after_refinement
    assert info["edge_defringe"]["specks_removed_pixels"] == 15 + 3 * after_refinement


@pytest.mark.parametrize("mode,edge,enabled", [(None, 512, True), ("CLASSIC", 4096, True),
                                               ("SIMULATION", 1024, False)])
def test_reconstruction_render(workspace, psd, service, monkeypatch, mode, edge, enabled):
    info = {"regions": {"face": [20, 20, 44, 50]}}
    monkeypatch.setattr(auto_rigger, "reconstruction_for", lambda _: info)
    monkeypatch.setattr(auto_rigger, "bind_parts", lambda *_: 2)
    execute = service.execute

    def render(op, req):
        if op == "view_render_poses" and req["viewport"]["left"]:
            service.calls.append((op, req))
            return {}
        return execute(op, req)

    monkeypatch.setattr(service, "execute", render)
    cfg = RigConfig(pose_target_long_edge=edge, render_face_closeup=enabled,
                    **({"back_hair_mode": mode} if mode else {}))
    report = auto_rigger.run_auto_rig(psd, workspace, config=cfg)
    assert dict(service.calls)["project_import_psd"]["preset"]["backHair"] == (mode or "SIMULATION")
    calls = [req for op, req in service.calls if op == "view_render_poses"]
    assert len(calls) == 1 + enabled and calls[0]["target_long_edge"] == 4096
    assert RigRunReport.model_validate_json((workspace / "rig_report.json").read_bytes()) == report
    if enabled:
        assert calls[1]["viewport"] == dict(mode="canvas_rect", left=4, top=4, width=56, height=62)
        assert calls[1]["target_long_edge"] == (1024 if edge == 512 else 2048)
        assert report.face_viewport == [4, 4, 56, 62]
        assert len(report.face_render_paths) == len(auto_rigger.DEFAULT_QA_POSES)
        assert all(Path(p).is_file() and Path(p).name.startswith("face_poses_")
                   for p in report.face_render_paths)
    else:
        assert not report.face_render_paths and not report.face_viewport


def test_plain_psd_single_render(workspace, psd, service):
    report = auto_rigger.run_auto_rig(psd, workspace)
    assert sum(op == "view_render_poses" for op, _ in service.calls) == 1
    assert not report.face_render_paths and not report.face_viewport


def test_native_closeups_and_rollback(workspace, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from wt_live2d.qa import qa_loop

    names = ["neutral", "blink", "smile_open"]
    regions = {"face": [35, 25, 65, 55], "eye": [36, 28, 64, 34], "mouth": [45, 42, 55, 48]}
    ref = Image.new("RGB", (120, 100), "white")
    ref.paste((100, 100, 100), (30, 20, 70, 60))
    ref.paste((30, 40, 50), (30, 20, 33, 60))
    source = workspace / "ref.png"
    ref.save(source)
    base = ref.crop((30, 20, 70, 60)).resize((320, 320), Image.Resampling.LANCZOS)
    paths, faces = [], []
    for name, box in zip(names, [None, (48, 64, 272, 112), (120, 176, 200, 224)]):
        full, face = workspace / f"{name}.png", workspace / f"face_{name}.png"
        ref.save(full)
        frame = base.copy()
        if box:
            frame.paste((160, 160, 160), box)
        frame.save(face)
        paths.append(str(full))
        faces.append(str(face))
    rig = RigRunReport(project_id="p", initial_state="a", final_state="b", psd_path="model.psd",
                       regions=regions, render_paths=paths, face_render_paths=faces,
                       face_viewport=[30, 20, 40, 40])
    sheet = workspace / "qa_detail_sheet.png"

    def verify(metrics):
        neutral, blink, smile = metrics
        assert neutral.region_mae == dict(face=0, eye=0, mouth=0)
        assert blink.region_change["eye"] == smile.region_change["mouth"] == 60
        assert blink.region_change["mouth"] == smile.region_change["eye"] == 0
        assert blink.region_change["face"] == pytest.approx(60 * 28 * 6 / 900)
        with Image.open(sheet) as result:
            np.testing.assert_array_equal(result.crop((2, 2, 318, 318)),
                                          base.resize((316, 316), Image.Resampling.LANCZOS))

    metrics = inspect_pose_renders(paths, pose_names=names)
    inspect_details(metrics, regions, source, sheet, closeup_paths=faces,
                    closeup_viewport=rig.face_viewport)
    verify(metrics)
    args = dict(rig_report=rig, reference_image_path=source, pose_names=names)
    report = run_qa_loop(workspace, **args)
    assert report.passed
    verify(report.rounds[0].pose_metrics)
    for bad_paths, rect in [(faces[:-1], rig.face_viewport), (faces, [30, 20, 0, 40]),
                            (faces[:2] + [str(workspace / "missing.png")], rig.face_viewport)]:
        metrics = inspect_pose_renders(paths, pose_names=names)
        inspect_details(metrics, regions, source, sheet, closeup_paths=bad_paths, closeup_viewport=rect)
        assert metrics[1].region_change["eye"] == 0

    # Force a repair, then a regression on full frames. Rollback must restore the first sheet.
    Image.new("RGB", base.size, (190, 190, 190)).save(faces[2])
    base.save(faces[1])
    monkeypatch.setattr(qa_loop, "DEFAULT_QA_POSES", [SimpleNamespace(name=n) for n in names])
    monkeypatch.setattr(qa_loop, "render_qa_poses", lambda *_: paths.copy())
    client = Mock(project_id="p", state="s")
    client.checkpoint.return_value = "before"
    report = run_qa_loop(workspace, **args, mcp_client=client,
                         repair_planner=lambda _: [dict(operation="edit", request={})])
    assert report.rounds[1].rolled_back
    assert report.rounds[1].pose_metrics[2].region_change["mouth"] == 0
    client.rollback.assert_called_once_with("before")
    with Image.open(sheet) as result:
        assert result.getpixel((800, 150)) == (190, 190, 190)


def test_stray_specks_gate_and_disclosure(workspace):
    a = np.zeros((100, 100, 4), np.uint8)
    a[20:30, 20:39] = 255
    for x in range(5, 65, 10):
        a[70:73, x:x+4] = 255
    a[80, 10:23] = 255
    a[85, 10] = 16
    assert measure_stray_specks(a) == (0, 0)
    a[20:30, 39] = 255
    assert measure_stray_specks(a) == (6, 72)
    assert measure_stray_specks(a, max_speck_area=200) == (7, 85)
    path = workspace / "neutral.png"
    Image.fromarray(a).save(path)
    args = dict(render_paths=[path], pose_names=["neutral"])
    blocked = run_qa_loop(workspace, **args)
    failure = "stray_specks: 6 specks (72 px)"
    assert not blocked.passed and blocked.rounds[0].pose_metrics[0].failures == [failure]
    assert run_qa_loop(workspace, **args, config=QAConfig(max_stray_speck_pixels=72)).passed
    with pytest.raises(ValueError, match="bypass_reason"):
        QAConfig(bypass_gates=["stray_specks"])
    cfg = QAConfig(bypass_gates=["stray_specks"], bypass_reason="Reviewed manually")
    report = run_qa_loop(workspace, **args, config=cfg)
    assert report.passed and report.bypassed_gates == [failure]
    data = json.loads((workspace / "qa_report.json").read_bytes())
    assert data["rounds"][0]["diagnostics"]["max_stray_speck_pixels"] == 72
    metric = data["rounds"][0]["pose_metrics"][0]
    assert (metric["stray_speck_count"], metric["stray_speck_pixels"]) == (6, 72)
    for suffix in ("html", "json"):
        text = (workspace / f"qa_report.{suffix}").read_text("utf8")
        assert failure in text and cfg.bypass_reason in text
