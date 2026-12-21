"""Local end-to-end fixtures for two-pass projection, native viewports and QA policy."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
from psd_tools import PSDImage
import pytest

from wt_live2d.orchestrator.pipeline import run_split_stage
from wt_live2d.qa.metrics import (
    apply_soft_gate_bypasses, build_qa_edge_sheet, classify_gate, inspect_pose_renders,
)
from wt_live2d.qa.qa_loop import run_qa_loop
from wt_live2d.rigging.auto_rigger import face_viewport_rect, render_qa_poses
from wt_live2d.schema.qa import PoseMetric, QAConfig, QAReport
from wt_live2d.schema.rig import RigRunReport
from wt_live2d.splitters.seethrough_adapter import (
    HEAD_PASS_ROLES, run_seethrough_split, unpack_seethrough_head_psd,
)


def layers(path):
    return {s["id"]: s for s in json.loads(path.read_bytes())["layers"]}


def test_head_projection(workspace):
    source = workspace / "original.png"
    Image.new("RGBA", (250, 450)).save(source)
    psd = PSDImage.new("RGBA", (200, 200))
    for name in ("eye", "face", "mouth", "hair_front", "hair_back", "body", "legwear"):
        psd.create_pixel_layer(Image.new("RGBA", (24, 12), "red"), name, left=40, top=60)
    raw = workspace / "head.psd"
    psd.save(raw)
    with pytest.raises(ValueError, match="dimensions"):
        unpack_seethrough_head_psd(raw, source, (50, -10, 100), workspace,
                                   allow_proportional_rescale=False)
    path = unpack_seethrough_head_psd(raw, source, (50, -10, 100), workspace)
    assert path == workspace / "seethrough_head_manifest.json"
    data = json.loads(path.read_bytes())
    assert (data["canvas_width"], data["canvas_height"]) == (250, 450)
    assert set(layers(path)) == HEAD_PASS_ROLES == {"face", "eye", "mouth", "hair_front"}
    for layer in data["layers"]:
        assert (layer["left"], layer["top"]) == (70, 20)
        with Image.open(workspace / layer["image_path"]) as image:
            assert image.size == (12, 6)


@pytest.mark.parametrize("transparent", [False, True])
def test_split_two_pass(workspace, monkeypatch, transparent):
    monkeypatch.delenv("SEETHROUGH_ARGS", raising=False)
    source = workspace / "original.png"
    image = Image.new("RGBA", (100, 200), "red")
    if transparent:
        image.putpixel((0, 0), (0, 0, 0, 0))
    image.save(source)
    script = workspace / "inference/scripts/inference_psd.py"
    script.parent.mkdir(parents=True)
    script.write_text("""
import sys
from PIL import Image
from psd_tools import PSDImage
with Image.open(sys.argv[2]) as im:
    head = im.size == (82, 82)
    if head:
        assert im.getpixel((0, 0)) == FILL
        assert im.getpixel((0, 11)) == (255, 0, 0, 255)
    else:
        assert im.size == (100, 200)
    psd = PSDImage.new("RGBA", im.size)
for name in ["body", "hair_back", "face", "eye"] + (["mouth"] if head else []):
    psd.create_pixel_layer(Image.new("RGBA", (9, 8), "blue" if head else "red"),
                           name, left=10, top=12)
psd.save(sys.argv[4])
""".replace("FILL", str((0,)*4 if transparent else (255,)*4)), encoding="utf8", newline="\n")
    Image.new("RGBA", (5, 5), "yellow").save(workspace / "fine.png")
    fine = dict(canvas_width=100, canvas_height=200, reference_image=str(source),
                layers=[dict(id="eye", name="eye", role="eye", z_index=0, image_path="fine.png")])
    (workspace / "fine_manifest.json").write_text(json.dumps(fine), encoding="utf8")
    if transparent:
        report = run_split_stage(None, source, None, workspace, backend="seethrough",
                                 seethrough_python=sys.executable, seethrough_repo=workspace,
                                 seethrough_head_pass=True)
    else:
        report = run_seethrough_split(source, None, workspace, python_exe=sys.executable,
                                       repo_dir=workspace, head_pass=True)
    assert report.backend == "hybrid"
    assert PSDImage.open(workspace / "seethrough_head_raw.psd").size == (82, 82)
    assert PSDImage.open(workspace / "seethrough_raw.psd").size == (100, 200)
    base = layers(workspace / "seethrough_manifest.json")
    merged = layers(Path(report.manifest_path))
    assert report.generated_layers == list(merged)
    assert "mouth" in merged and merged["eye"]["image_path"] == "fine.png"
    assert base["eye"]["image_path"].startswith("seethrough_head_layers/")
    assert (merged["face"]["left"], merged["face"]["top"]) == (19, 1)
    for key in ("hair_back", "body"):
        assert merged[key]["image_path"].startswith("seethrough_layers/")
        assert merged[key]["left"] == 10


def test_face_viewport(workspace):
    assert face_viewport_rect({"face": [0, 5, 20, 23]}, (100, 100)) == (0, 0, 36, 39)
    assert face_viewport_rect({"face": [50, 40, 100, 100]}, (100, 100)) == (25, 20, 75, 80)
    for bad in (None, [], [1, 1, 1, 3], [2, 1, 0, 2], [110, 2, 120, 3], ["1", 2, 3, 4]):
        assert face_viewport_rect({"face": bad}, (100, 100)) is None
    png = workspace / "frame.png"
    Image.new("RGBA", (20, 20)).save(png)

    def call(name, request):
        assert name == "view_render_poses"
        assert request["viewport"] == dict(mode="canvas_rect", left=2, top=5, width=32, height=44)
        assert request["target_long_edge"] == 1024
        return SimpleNamespace(images=[png.read_bytes()]*2, data={})

    client = SimpleNamespace(call=call)
    paths = render_qa_poses(client, QAConfig(), workspace, viewport_rect=(2, 5, 32, 44),
                            filename_prefix="face")
    assert [Path(p).name for p in paths] == ["face_01.png", "face_02.png"]
    assert all(Path(p).read_bytes() == png.read_bytes() for p in paths)
    with pytest.raises(ValueError):
        render_qa_poses(client, QAConfig(), workspace, viewport_rect=(0, 0, 0, 4))


@pytest.mark.parametrize("reason", [None, "", "  "])
def test_reason_required(reason):
    with pytest.raises(ValueError, match="bypass_reason is required"):
        QAConfig(bypass_gates=["neutral_mae"], bypass_reason=reason)


@pytest.mark.parametrize("failure,code", [
    ("Unreadable PNG: bad", "unreadable_png"), ("blank opaque frame", "blank_opaque_frame"),
    ("alpha_ratio below minimum", "alpha_ratio"), ("Missing neutral pose", "missing_neutral"),
    ("interior_hole_ratio above maximum", "interior_hole"),
    ("motion_hole_tear: +0.0030 vs neutral", "motion_hole_tear"),
    ("Insufficient face motion", "insufficient_motion"), ("export_error: bad", "export_error"),
    ("No pose renders supplied", "no_renders"),
])
def test_hard_gates(failure, code):
    assert classify_gate(failure) == (code, False)
    metric = PoseMetric(pose_name="neutral", image_path="x", width=10, height=10, alpha_ratio=1,
                        interior_hole_pixels=0, interior_hole_ratio=0, border_clip_ratio=0,
                        passed=False, failures=[failure, "Neutral face drift: 21.00"])
    cfg = QAConfig(bypass_gates=[code, "region_drift_face"], bypass_reason="approved")
    assert apply_soft_gate_bypasses([metric], cfg) == ["Neutral face drift: 21.00"]
    assert not metric.passed and metric.failures == [failure]


def test_motion_tear_and_min_pixels(workspace):
    neutral = workspace / "neutral.png"
    turn = workspace / "turn.png"
    image = Image.new("RGBA", (120, 120))
    image.paste("blue", (10, 10, 110, 110))
    image.save(neutral)
    image.paste((0, 0, 0, 0), (40, 40, 45, 46))
    image.save(turn)
    cfg = QAConfig(bypass_gates=["motion_hole_tear"], bypass_reason="test")
    report = run_qa_loop(workspace, config=cfg, render_paths=[turn, neutral],
                         pose_names=["angle_x_left", "neutral"])
    assert not report.passed and not report.bypassed_gates
    current = report.rounds[0]
    assert current.diagnostics["max_motion_hole_delta"] == pytest.approx(.003)
    assert current.pose_metrics[0].failures == ["motion_hole_tear: +0.0030 vs neutral"]
    image.paste("blue", (40, 40, 45, 44))
    image.save(turn)
    metrics = inspect_pose_renders([neutral, turn], pose_names=["neutral", "angle_x_left"],
                                   config=QAConfig(max_motion_hole_increase_ratio=0))
    assert metrics[1].passed and metrics[1].interior_hole_pixels == 10


def test_soft_policy_and_audit(workspace):
    paths = []
    for name, gray in [("ref", 30), ("neutral", 60), ("angle_x_left", 90), ("angle_x_right", 63)]:
        image = Image.new("RGBA", (240, 240))
        image.paste((gray, gray, gray, 255), (0, 0, 180, 210))
        path = workspace / (name + ".png")
        image.save(path)
        paths.append(str(path))
    regions = dict(face=[10, 10, 100, 100], eye=[20, 20, 60, 40], mouth=[20, 60, 70, 90])
    rig = RigRunReport(project_id="p", initial_state="s", final_state="t", psd_path="model",
                       render_paths=paths[1:], regions=regions)
    kwargs = dict(rig_report=rig, pose_names=["neutral", "angle_x_left", "angle_x_right"],
                  reference_image_path=paths[0])
    blocked = run_qa_loop(workspace, **kwargs)
    assert not blocked.passed and not blocked.bypassed_gates
    failures = [f for m in blocked.rounds[0].pose_metrics for f in m.failures]
    codes = {classify_gate(f) for f in failures}
    assert codes == {(key, True) for key in ("neutral_mae", "border_clip", "region_drift_face",
                                              "region_drift_eye", "region_drift_mouth",
                                              "bilateral_asymmetry")}
    assert blocked.rounds[0].pose_metrics[2].failures[-1].startswith("bilateral_asymmetry:")
    cfg = QAConfig(bypass_gates=["neutral_mae", "border_clip", "region_drift", "bilateral_asymmetry"],
                   bypass_reason="accepted <preview>")
    result = run_qa_loop(workspace, config=cfg, **kwargs)
    assert result.passed
    saved = QAReport.model_validate_json((workspace / "qa_report.json").read_bytes())
    assert saved == result
    current = saved.rounds[0]
    assert current.diagnostics["bilateral_asymmetry_ratio"] == pytest.approx(10)
    assert saved.bypass_reason == current.bypass_reason == cfg.bypass_reason
    assert saved.bypassed_gates == current.bypassed_gates == list(dict.fromkeys(failures))
    html = Path(saved.html_report_path).read_text(encoding="utf8")
    assert "accepted &lt;preview&gt;" in html and all(f in html for f in failures)
    assert "Edge &amp; Halo Audit (400%)" in html and 'src="qa_edge_sheet.png"' in html
    assert Path(saved.edge_sheet_path) == workspace / "qa_edge_sheet.png"
    with Image.open(saved.edge_sheet_path) as sheet:
        assert sheet.size == (642, 640)
    Path(paths[-1]).write_bytes(Path(paths[1]).read_bytes())
    still = run_qa_loop(workspace, config=cfg, **kwargs)
    assert not still.passed
    assert still.rounds[0].pose_metrics[-1].failures == ["Insufficient face motion"]


def test_edge_sheet_and_legacy_json(workspace):
    output = workspace / "edges.png"
    source = workspace / "neutral.png"
    source.write_bytes(b"broken")
    assert build_qa_edge_sheet(source, output) is None
    image = Image.new("RGBA", (100, 100), "white")
    image.save(source)
    assert build_qa_edge_sheet(source, output) is None
    image.paste((0, 0, 0, 0), (0, 0, 25, 100))
    image.save(source)
    assert build_qa_edge_sheet(source, output) == output
    with Image.open(output) as sheet:
        assert sheet.size == (642, 320)
        assert sheet.getpixel((0, 0)) == (17, 21, 28)
        assert sheet.getpixel((322, 0)) != sheet.getpixel((330, 0))
    old = QAReport.model_validate_json(json.dumps(dict(
        passed=True, rounds_executed=1, max_repair_rounds=0, summary="legacy",
        rounds=[dict(round_index=1, passed=True, hard_metrics_passed=True)])))
    assert old.edge_sheet_path is None and not old.bypassed_gates and not old.rounds[0].diagnostics


def test_edge_audit_uses_neutral_grid_cell(workspace):
    grid = Image.new("RGBA", (300, 100), "red")
    grid.paste((0, 0, 0, 0), (100, 0, 125, 100))
    grid.paste("blue", (125, 0, 200, 100))
    path = workspace / "grid.png"
    grid.save(path)
    report = run_qa_loop(workspace, render_paths=[path],
                         pose_names=["angle_x_left", "neutral", "angle_x_right"])
    with Image.open(report.edge_sheet_path) as sheet:
        assert sheet.getpixel((0, 0)) == (17, 21, 28)
        assert sheet.getpixel((120, 0)) == (0, 0, 255)


@pytest.mark.parametrize("face", [[900, 800, 1200, 1100], [-1, 20, 40, 50], [30, 20, 30, 50]])
def test_edge_audit_rejects_invalid_unscaled_face(workspace, face):
    from wt_live2d.qa.qa_loop import _edge_audit

    path = workspace / "neutral.png"
    image = Image.new("RGBA", (300, 300))
    image.paste("blue", (40, 30, 210, 260))
    image.save(path)
    record = SimpleNamespace(render_paths=[path], pose_metrics=inspect_pose_renders([path]))
    expected = build_qa_edge_sheet(path, workspace / "outline.png")
    actual = _edge_audit(record, workspace, SimpleNamespace(regions={"face": face}), None)
    assert actual.read_bytes() == expected.read_bytes()
    with Image.open(actual) as sheet:
        top = sheet.crop((0, 0, sheet.width, sheet.height//2))
        assert any(color == (0, 0, 255) for _, color in top.getcolors())


def test_qa_pre_rig_diagnostics(workspace):
    folder = workspace / "post"
    folder.mkdir()
    for name in ("cyan.png", "map.png"):
        Image.new("RGBA", (80, 80), "cyan").save(folder / name)
    post = folder / "postprocess_report.json"
    post.write_text(json.dumps(dict(
        layer_diagnostics=dict(p99_max_channel_diff=17, pct_pixels_le8=99.5),
        pre_rig_audit=dict(cyan_preview_path="cyan.png", exposure_map_path="map.png",
                           imprint_pairs=[{}, {}], max_imprint_corr=.85,
                           structure_checks=dict(semi_ring_leak_pixels=3, fragmented_layers=["hair"],
                                                 max_layer_components=4, total_far_stray_pixels=16,
                                                 jaw_jitter_pct=2, back_hair_face_cov_pct=3,
                                                 min_visible_texture_ratio=.9)))), encoding="utf8")
    report = run_qa_loop(workspace, render_paths=[folder / "cyan.png"], pose_names=["neutral"],
                         postprocess_report_path=post)
    html = Path(report.html_report_path).read_text(encoding="utf8")
    assert "<h2>Pre-Rig &amp; Pixel Diagnostics</h2><table>" in html
    assert "Pre-Rig Cyan Backdrop" in html and "Pre-Rig Exposure &amp; Stray Map" in html
    assert html.count("data:image/png;base64,") >= 2
    for key, value in (("imprint_pairs", 2), ("fragmented_layers", 1), ("pct_pixels_le8", 99.5),
                       ("total_far_stray_pixels", 16), ("min_visible_texture_ratio", .9)):
        assert f"{key}</th><td>{value}</td>" in html
    assert all(key in html for key in ("max_motion_hole_delta", "max_stray_speck_pixels",
                                       "bilateral_asymmetry_ratio"))
    assert all(token not in html for token in ("<style", "style=", "<script", "innerHTML"))
