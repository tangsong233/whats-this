import hashlib
import json

import cv2
import numpy as np
import pytest

from wt_live2d.cli import main
from wt_live2d.postprocess.pixel_restorer import Layer, composite, restore_layers
from wt_live2d.qa import pre_rig_audit
from wt_live2d.qa.motion_audit import (
    audit_mesh_trace, audit_motion_contacts, fit_two_axis_correction,
)
from wt_live2d.qa.pre_rig_audit import audit_layers_pre_rig
from wt_live2d.schema.project import LayerSpec
from wt_live2d.splitters.source_parts import rebuild_parts, _hair_shadow_ratio
from test_rebuild import fixture_layers


def layer(key, z, pixels, **kw):
    return Layer(LayerSpec(id=key, name=key, z_index=z, image_path="part.png", **kw), pixels)


def texture(size=96):
    img = np.full((size, size, 4), 255, np.uint8)
    img[..., :3] = np.random.default_rng(58).integers(25, 220, (size, size, 3), dtype=np.uint8)
    return img


def test_imprints_filter_and_alpha():
    ref = texture()
    a = layer("back", 1, ref.copy())
    b = layer("front", 2, ref.copy())
    result = audit_layers_pre_rig([b, a])
    assert result["max_imprint_corr"] == 1
    assert result["imprint_pairs"] == [dict(front_id="front", front_name="front", back_id="back",
                                            back_name="back", corr=1., samples=46**2)]
    a.rgba[..., 3] = 239
    assert not audit_layers_pre_rig([a, b])["imprint_pairs"]
    a.rgba[:] = 255
    assert audit_layers_pre_rig([a, b])["max_imprint_corr"] == 0.
    a.spec.visible = False
    b.spec.opacity = 0
    empty = audit_layers_pre_rig([])
    assert len(empty) == 10 and empty["structure_checks"] == {}
    assert audit_layers_pre_rig([a, b, layer("blend", 3, ref, blend_mode="screen")]) == empty


def test_jaw_and_four_connected_voids():
    ref = texture()
    face = layer("001_face_base", 1, ref.copy())
    back = layer("002b_hair_back", 0, ref.copy())
    back.rgba[:10, :10, 3] = 0
    back.rgba[10:20, 10:20, 3] = 0
    checks = audit_layers_pre_rig([face, back])["structure_checks"]
    assert checks["jaw_jitter_pct"] == 0.
    assert checks["back_hair_face_cov_pct"] == round(100-20000/96**2, 2)
    assert checks["back_hair_face_hole_pct"] == round(10000/96**2, 2)
    face.rgba[::2, :2, 3] = 0
    assert audit_layers_pre_rig([face])["structure_checks"]["jaw_jitter_pct"] == 50.


def test_safe_texture_uses_visible_owner_and_one_render(monkeypatch, workspace):
    ref = texture()
    a = layer("under", 0, ref.copy())
    b = layer("blur", 1, cv2.GaussianBlur(ref, (0, 0), 3))
    assert audit_layers_pre_rig([a], ref)["structure_checks"]["min_visible_texture_ratio"] == 1
    calls = []

    def render(*args, **kwargs):
        calls.append(1)
        return composite(*args, **kwargs)

    monkeypatch.setattr(pre_rig_audit, "composite", render)
    checks = audit_layers_pre_rig([a, b], ref, out_dir=workspace)["structure_checks"]
    assert calls == [1]
    assert checks["worst_texture_layer"] == "blur"
    assert checks["min_visible_texture_ratio"] < .1
    assert [s["id"] for s in checks["smoothed_layers"]] == ["blur"]
    assert checks["smoothed_layers"][0]["pixels"] == 92**2


@pytest.mark.parametrize("mode", ["clean", "ghost", "tiny", "green", "all_green"])
def test_backing_and_visible_source(mode):
    layers, src = fixture_layers()
    src[..., 3] = 0
    src[6:74, 6:74, 3] = 255
    src[8:72, 8:72, :3] = texture(64)[..., :1]
    img = np.zeros_like(src)
    img[8:72, 8:72] = [40, 35, 51, 255]
    if mode == "ghost":
        img[8:72, 8:72] = src[8:72, 8:72]
    if mode == "green":
        img[25:40, 25:40] = [90, 130, 30, 255]
    if mode == "all_green":
        img[8:72, 8:72] = [90, 130, 30, 255]
    if mode == "tiny":
        layers[1].rgba[10:15, 10:20] = 0
        src[10:15, 10:20, :3] = [190, 20, 30]
    layers.insert(1, layer("051_outer_inner", 0, img))
    parts, _ = rebuild_parts(layers, src)
    backing = next(p.rgba for p in parts if p.spec.name == "051_outer_inner")
    if mode in ("ghost", "all_green"):
        assert backing[25:55, 25:55, :3].std() < 8
    else:
        assert np.all(backing[25:55, 25:55, :3] == [40, 35, 51])
    if mode == "tiny":
        np.testing.assert_array_equal(backing[11:14, 12:18], src[11:14, 12:18])
    np.testing.assert_array_equal(composite(parts, src)[6:74, 6:74], src[6:74, 6:74])


def test_crown_excludes_pin_and_softens_bangs():
    layers, src = fixture_layers()
    for z, (key, box) in enumerate([
        ("hair_crown", np.s_[8:29, 10:70]), ("bangs_center", np.s_[13:29, 10:70]),
        ("hairpins", np.s_[16:25, 30:50]),
    ], 10):
        img = np.zeros_like(src)
        img[box] = [120, 85, 45, 255]
        layers.append(layer(f"{z}_{key}", z, img))
        src[box] = img[box]
    src[13:29:2, 10:70, :3] = [200, 150, 100]
    src[15:26, 29:51, :3] = [20, 30, 235]
    parts, _ = rebuild_parts(layers, src)
    crown = next(p.rgba for p in parts if "hair_crown" in p.spec.id)
    assert crown[20, 40, 2] < 110
    assert np.abs(np.diff(crown[15:25, 18, 0].astype(int))).max() < 10
    np.testing.assert_array_equal(crown[9:12, 12:68], src[9:12, 12:68])


@pytest.mark.parametrize("color", [(230, 175, 55), (220, 100, 155), (140, 75, 35), (220, 60, 45)])
def test_warm_locks_use_painted_shade(color):
    layers, src = fixture_layers()
    layers[1].rgba[:, :25] = 0
    src[6:74, 6:25, :3] = [55, 155, 165]
    img = np.zeros_like(src)
    img[8:72, 12:29] = [*color, 255]
    src[8:72, 12:29] = img[8:72, 12:29]
    shade = np.uint8(np.array(color)*.65)
    src[8:33, 12:29, :3] = shade
    layers.append(layer("010_side_hair_l", 10, img))
    parts, _ = rebuild_parts(layers, src)
    assert np.allclose(parts[0].rgba[55, 20, :3], shade, atol=2)
    np.testing.assert_array_equal(parts[0].rgba[50:60, 7:10], src[50:60, 7:10])
    assert np.allclose(_hair_shadow_ratio([]), .88)


@pytest.mark.parametrize("key,name", [("NoSe_1", "part"), ("part", "鼻影"), ("part", "NOSE")])
def test_nose_guard(key, name):
    src = np.full((96, 96, 4), 255, np.uint8)
    face = layer("skin", 0, src.copy(), role="face")
    face.rgba[..., :3] = 230
    nose = layer(key, 1, np.zeros_like(src), restore_policy="keep")
    nose.spec.name = name
    nose.rgba[40, 40] = 255
    restore_layers([face, nose], src, max_shift=0)
    assert face.rgba[40, 44, 0] == 230 and face.rgba[40, 45, 0] == 255
    nose.spec.opacity = 0
    restore_layers([face, nose], src, max_shift=0)
    assert face.rgba[40, 44, 0] == 255


def mesh():
    return dict(fps=20, triangles=[0, 1, 2, 0, 1, 3], frames=[
        dict(vertices=[0, 0, 2, 0, 0, y, 0, .01], driver=d)
        for y, d in [(2, 0), (1, 1), (.02, -.99), (-2, 0)]])


def test_mesh_frame_indices_and_rest_slivers():
    data = mesh()
    report = audit_mesh_trace(data)
    assert report == dict(passed=False, frame_count=4, triangle_count=2, active_triangles=1,
                          skipped_sliver_triangles=1, inverted_frames=[3], collapsed_frames=[2],
                          max_travel_px=4., longest_limit_s=.1)
    data["frames"] = data["frames"][:2]
    data["frames"][1]["vertices"] = [[0, 0], [2, 0], [0, 1], [0, .01]]
    assert audit_mesh_trace(data)["passed"]
    data["triangles"][-1] = 0
    assert audit_mesh_trace(data)["skipped_sliver_triangles"] == 1
    with pytest.raises(ValueError):
        audit_mesh_trace(data, min_rest_double_area=0)


@pytest.mark.parametrize("value", [dict(fps=0), dict(fps=1001), dict(fps=float("inf")),
                                   dict(triangles=[0, 0, 1]), dict(triangles=[0., 1., 2.]),
                                   dict(triangles=[]), dict(triangles=[-1, 0, 2]),
                                   dict(triangles=[0, 1, 4]), dict(frames=[])])
def test_mesh_invalid(value):
    with pytest.raises(ValueError):
        audit_mesh_trace({**mesh(), **value})


@pytest.mark.parametrize("field,value", [("vertices", [1, 2, 3]), ("vertices", [[1, 2]]),
                                         ("vertices", [float("nan")]*8), ("driver", float("inf"))])
def test_bad_frame(field, value):
    data = mesh()
    data["frames"][1][field] = value
    with pytest.raises(ValueError):
        audit_mesh_trace(data)


def contacts():
    profile = dict(minFrames=3, coverage={"yaw": [-1, 1]}, checks={
        "hand": dict(kind="pin", limit=5, reduceMean=True),
        "sleeve": dict(kind="slide", freeTravel=4, limit=1),
        "cuff": dict(kind="overlap", minOverlap=3, limit=1),
        "hair": dict(kind="depth", minTurn=.5, sign=-1, minTravel=2, limit=0)})
    rows = [[0, 0, 3, 4], [0, 0, 0, 0], [0, 0, 1, 0]]
    trace = dict(poses=[dict(yaw=y) for y in (-1, 0, 1)], before={"hand": [rows[0]]*3},
                 after=dict(hand=rows, sleeve=rows, cuff=[[2], [3], [4]], hair=[[-1, 3], [0, 5], [1, -2]]))
    return trace, profile


def test_contacts_metrics_and_coverage():
    trace, profile = contacts()
    report = audit_motion_contacts(trace, profile)
    assert report["passed"]
    assert report["trace_sha256"] == hashlib.sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest()
    checks = report["checks"]
    hand = checks["hand"]
    assert hand["mean"] == 2 and hand["before_mean"] == 5 and hand["p95"] == pytest.approx(4.6)
    assert hand["worst_frame"] == 0 and hand["worst_pose"] == {"yaw": -1}
    assert checks["sleeve"]["peak"] == checks["cuff"]["peak"] == 1
    trace["after"]["hair"][2][1] = 1
    depth = audit_motion_contacts(trace, profile)["checks"]["hair"]
    assert not depth["passed"] and depth["peak"] == 3 and depth["worst_frame"] == 2
    trace["after"]["hair"][2] = [0, 0]
    assert not audit_motion_contacts(trace, profile)["passed"]
    profile["checks"]["hair"]["requireBothDirections"] = False
    assert audit_motion_contacts(trace, profile)["passed"]
    trace["before"]["hand"] = trace["after"]["hand"]
    assert not audit_motion_contacts(trace, profile)["checks"]["hand"]["passed"]
    profile["coverage"]["yaw"] = [-2, 2]
    assert audit_motion_contacts(trace, profile)["coverage_failures"] == ["yaw"]


@pytest.mark.parametrize("key,row", [("hand", [1, 2]), ("sleeve", [1, 2, 3, float("inf")]),
                                     ("hair", [float("nan"), 3]), ("cuff", [1, 2])])
def test_invalid_contacts(key, row):
    trace, profile = contacts()
    trace["after"][key][0] = row
    with pytest.raises(ValueError):
        audit_motion_contacts(trace, profile)


def test_missing_baseline_and_invalid_profile():
    trace, profile = contacts()
    del trace["before"]
    with pytest.raises(ValueError):
        audit_motion_contacts(trace, profile)
    for bad in (dict(checks={}), dict(minFrames=4), dict(coverage={"yaw": [0, float("inf")]})):
        with pytest.raises(ValueError):
            audit_motion_contacts(contacts()[0], {**profile, **bad})


def test_fit():
    fit = fit_two_axis_correction([[2, 1], [0, 1]], [6, 2])
    np.testing.assert_allclose(fit["delta"], [-1, -1])
    assert 1 < fit["cond"] < 3
    for matrix in ([[1, 1], [1, 1]], [[1, 0], [0, 1e-6]], np.eye(2)*1e-12, [1, 2]):
        with pytest.raises(ValueError):
            fit_two_axis_correction(matrix, [1, 2])
    for residual, fraction in [([0, float("nan")], 1), ([1], 1), ([1, 2], 0), ([1, 2], 1.1)]:
        with pytest.raises(ValueError):
            fit_two_axis_correction(np.eye(2), residual, fraction=fraction)


def test_cli(workspace, capsys):
    data = workspace / "trace.json"
    out = workspace / "report.json"
    profile = workspace / "profile.json"
    data.write_text(json.dumps(mesh()), encoding="utf-8")
    args = ["audit-motion", "--mesh-trace", str(data)]
    assert main([*args, "--out", str(out)]) == 1
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(capsys.readouterr().out)
    trace, rules = contacts()
    data.write_text(json.dumps(trace), encoding="utf-8")
    profile.write_text(json.dumps(rules), encoding="utf-8")
    contact = ["audit-motion", "--contact-trace", str(data)]
    assert main([*contact, "--contact-profile", str(profile)]) == 0
    assert json.loads(capsys.readouterr().out)["passed"]
    for argv in (contact, ["audit-motion"], args+contact[1:], args+["--min-rest-area", "bad"],
                 args+["--contact-profile", str(profile)]):
        assert main(argv) == 1
    data.write_text("{", encoding="utf-8")
    assert main(args) == 1


def test_single_pixel_and_translucent_composite():
    pixels = np.zeros((8, 9, 4), np.uint8)
    pixels[1, 2] = [40, 50, 60, 255]
    bottom = layer("bottom", 0, pixels)
    top = layer("top", 1, np.zeros_like(pixels))
    top.rgba[1, 2] = [80, 90, 100, 128]
    top.rgba[4, 3] = [60, 120, 180, 110]
    expected = top.rgba.copy()
    expected[1, 2] = [60, 70, 80, 255]
    np.testing.assert_array_equal(composite([bottom, top], pixels), expected)
    assert audit_layers_pre_rig([bottom, top], expected)["imprint_pairs"] == []
