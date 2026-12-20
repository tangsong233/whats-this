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
from wt_live2d.splitters.source_parts import (
    _clean_mask, _feather_hidden, _hair_shadow_ratio, _imprint_score, _material, _rgb_to_lab,
    _synthesize_hidden_underlayer, rebuild_parts,
)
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
    assert type(checks["back_hair_face_cov_pct"]) is float
    assert type(checks["back_hair_face_hole_pct"]) is float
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


HAIR_COLORS = [(235, 181, 53), (231, 124, 178), (204, 48, 33),
               (117, 64, 34), (20, 18, 21), (132, 142, 197)]


@pytest.mark.parametrize("color", HAIR_COLORS)
def test_lab_snap_preserves_painted_forehead(color):
    layers, src = fixture_layers()
    src[..., 3] = 0
    src[6:74, 6:74, 3] = 255
    skin = src[10, 10, :3].copy()
    face = layers[1].rgba
    face[6:74, 6:74, :3] = skin
    face[39:44, 30:50, :3] = [237, 182, 162]
    bang = np.zeros_like(src)
    bang[37:47, 20:60] = [*color, 255]
    src[37:47, 20:60] = bang[37:47, 20:60]
    # Outside the forehead growth band, only the narrow snap may claim ink.
    ink = np.uint8(np.array(color)*.45)
    bang[46, 28:52, 3] = 155
    src[46:49, 28:52, :3] = ink
    src[48, 54, :3] = ink  # isolated, separated from the strand by skin
    layers.append(layer("010_bangs_center", 10, bang))
    parts, _ = rebuild_parts(layers, src)
    top, base = parts[-1].rgba, parts[1].rgba
    assert (top[46:49, 29:51, 3] == 255).all()
    assert not top[49, 29:51, 3].any()
    assert top[48, 54, 3] == 0
    np.testing.assert_array_equal(base[39:44, 30:50], face[39:44, 30:50])
    assert (base[46:49, 29:51, :3] == skin).all()
    np.testing.assert_array_equal(composite(parts, src)[6:74, 6:74], src[6:74, 6:74])


@pytest.mark.parametrize("color", HAIR_COLORS)
def test_long_hair_bridge_and_rejected_back_paint(color):
    layers, src = fixture_layers()
    src = np.pad(src, ((0, 180), (45, 45), (0, 0)))
    src[..., 3] = 0
    src[6:74, 51:119, 3] = 255
    for item in layers:
        item.rgba = np.pad(item.rgba, ((0, 180), (45, 45), (0, 0)))
    back = layers[0].rgba
    back[6:74, 33:137] = [120, 184, 177, 255]
    src[6:74, 33:51] = src[6:74, 119:137] = [*color, 255]
    coat = np.zeros_like(src)
    coat[74:205, 33:137] = [75, 92, 105, 255]
    src[74:205, 33:137] = coat[74:205, 33:137]
    layers.append(layer("010_outer_front", 10, coat))
    for i, (key, x) in enumerate([("side_hair_l", 33), ("side_hair_r", 119)], 11):
        lock = np.zeros_like(src)
        lock[10:70, x:x+10] = [*color, 255]
        layers.append(layer(f"{i}_{key}", i, lock))
    for x in (15, 137):
        src[135:205, x:x+18] = [*color, 255]
    parts, _ = rebuild_parts(layers, src)
    hair = parts[0].rgba
    assert cv2.connectedComponents((hair[..., 3] > 0).view(np.uint8))[0] == 2
    bridge = hair[96:145, 60:110]
    assert (bridge[..., 3] == 255).all()
    assert np.max(np.abs(bridge[..., :3].astype(float)-color)) < 22
    assert np.abs(np.diff(bridge[..., :3].astype(int), axis=1)).max() <= 1
    np.testing.assert_array_equal(composite(parts, src)[6:205], src[6:205]*(
        src[6:205, :, 3:] > 0))


@pytest.mark.parametrize("color", HAIR_COLORS)
def test_hidden_material_gates_and_imprint(color):
    src = texture()
    src[..., :3] = src[..., :1]  # Texture without chroma-key pixels.
    src[:20, :, :3] = color
    seen = np.indices(src.shape[:2])[0] < 20
    empty = np.zeros_like(seen)
    lab = _rgb_to_lab(src[..., :3])
    assert lab.dtype == np.float32
    assert 0 <= lab[..., 0].min() <= lab[..., 0].max() <= 100

    def render(tile):
        return _synthesize_hidden_underlayer(
            "torso_chest", tile, src[..., :3], lab, seen, ~seen, 1, empty, empty, empty)

    paint = src.copy()
    paint[..., :3] = color
    paint[32:42, 20:70, :3] = [123, 99, 84]
    paint[55:65, 20:70, :3] = [113, 124, 32]
    paint[80:, :, 3] = 0
    clean = render(paint)
    np.testing.assert_array_equal(clean[32:42], paint[32:42, :, :3])
    assert (clean[55:] == color).all()
    paint[..., :3] = [120, 184, 177]
    assert (render(paint)[25:] == color).all()
    assert _imprint_score(src, src, ~seen) > .95
    softened = render(src)
    assert _imprint_score(src, softened, ~seen) < .35
    assert softened[40:80].std() < 8


def test_hidden_imprint_after_extension_preserves_separate_clean_texture():
    tile = texture()
    tile[..., :3] = tile[..., :1]
    source = tile[..., :3].copy()
    copied = np.zeros(tile.shape[:2], bool)
    copied[8:28, 8:28] = True
    independent = np.zeros_like(copied)
    independent[36:92, 36:92] = True
    tile[independent, :3] = source[:56, :56].reshape(-1, 3)
    tile[8:28, 26:28] = 0
    hidden = copied | independent
    clean = _clean_mask(tile)
    for step in (2, 4):
        assert _imprint_score(source, tile, copied & clean, step) == 0
        assert _imprint_score(source, tile, hidden & clean, step) <= .65
    assert _imprint_score(source, source, copied) > .95

    empty = np.zeros_like(hidden)
    result = _synthesize_hidden_underlayer(
        "fabric", tile, source, _rgb_to_lab(source), ~hidden, hidden, 1, empty, empty, empty)
    assert _imprint_score(source, result, copied) < .35
    np.testing.assert_array_equal(result[independent], tile[independent, :3])


@pytest.mark.parametrize("ghost", [False, True])
def test_extension_excludes_ink_and_green_cut_before_blur(ghost):
    paint = np.full((96, 96, 4), 255, np.uint8)
    paint[..., :3] = [235, 202, 189]
    paint[80:, :, 3] = 0
    if ghost:
        paint[20:65, :, :3] = texture()[20:65, :, :1]
    source = paint[..., :3].copy()
    seen = np.indices(paint.shape[:2])[0] < 12
    empty = np.zeros_like(seen)

    def render(tile):
        return _synthesize_hidden_underlayer(
            "torso_chest", tile, source, _rgb_to_lab(source), seen, ~seen, 3, empty, empty, empty)

    expected = render(paint)
    paint[77:80, :48, :3] = [60, 31, 20]
    paint[77:80, 48:, :3] = [150, 158, 148]
    assert _clean_mask(paint)[77:80].all()
    assert (_imprint_score(source, paint, ~seen & _clean_mask(paint), 3) > .65) == ghost
    actual = render(paint)
    np.testing.assert_array_equal(actual[80:], expected[80:])
    if ghost:
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_array_equal(actual[:80], paint[:80, :, :3])


def test_hidden_feather_rejects_ink_but_blends_similar_tones():
    tile = np.full((2, 12, 4), 255, np.uint8)
    source = np.zeros_like(tile[..., :3])
    source[:, 0] = [[51, 30, 20], [225, 195, 177]]
    replacement = np.full_like(source, [243, 213, 195])
    seen = np.indices(tile.shape[:2])[1] == 0
    distance = cv2.distanceTransform((~seen).view(np.uint8), cv2.DIST_L2, 5)
    _feather_hidden(tile, source, seen, replacement, ~seen, distance, 3)
    assert (tile[:, 0] == 255).all() and (tile[..., 3] == 255).all()
    np.testing.assert_array_equal(tile[0, 1:, :3], replacement[0, 1:])
    np.testing.assert_array_equal(tile[1, 1:9, :3], source[1, 0] + 2*np.arange(1, 9)[:, None])
    np.testing.assert_array_equal(tile[1, 9:, :3], replacement[1, 9:])


def test_material_sample_limits_and_bounded_alignment():
    tile = np.full((16, 20, 4), 255, np.uint8)
    tile[..., :3] = [150, 150, 150]
    clean = _clean_mask(tile)
    lab = _rgb_to_lab(tile[..., :3])
    index = np.arange(clean.size).reshape(clean.shape)
    wrong = lab + [0, 17, 0]
    assert _material("leg_l", tile, index < 63, clean, lab) is None
    np.testing.assert_array_equal(_material("leg_l", tile, clean, index < 127, wrong), 0)
    assert _material("leg_l", tile, clean, index < 128, wrong) is None
    assert _material("leg_l", tile, clean, clean, lab+[33, 0, 0]) is None
    shifted = lab + [20, 10, -10]
    np.testing.assert_array_equal(_material("leg_l", tile, clean, index < 255, shifted), 0)
    np.testing.assert_array_equal(_material("leg_l", tile, clean, index < 256, shifted), [14, 8, -8])
    shadow = lab.copy()
    shadow[:12, :, 0] -= 25
    np.testing.assert_array_equal(_material("neck", tile, clean, clean, shadow), 0)


@pytest.mark.parametrize("collar", [True, False])
def test_interleaved_neck_and_shirt_follow_visible_material(collar):
    layers, src = fixture_layers()
    src[..., 3] = 0
    src[6:74, 6:74, 3] = 255
    skin, fabric = (227, 168, 143), (45, 41, 64)
    for z, (key, rows, color) in enumerate([
        ("torso_chest", slice(45, 72), fabric),
        ("neck", slice(35, 65), skin),
        ("outer_front", slice(65, 72), fabric),
    ], 10):
        img = np.zeros_like(src)
        img[rows, 20:60] = [*color, 255]
        src[rows, 20:60] = img[rows, 20:60]
        layers.append(layer(f"{z}_{key}", z, img))
    if collar:
        src[45:65, 20:60, :3] = fabric
    parts, _ = rebuild_parts(layers, src)
    assert (parts[-2].rgba[48:61, 25:55, :3] == skin).all()
    assert (parts[-1].rgba[48:61, 25:55, 3] == (255 if collar else 0)).all()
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
