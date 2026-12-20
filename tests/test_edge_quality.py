import time

import cv2
import numpy as np
import pytest
from PIL import Image

from wt_live2d.orchestrator.pipeline import run_refine_pipeline
from wt_live2d.postprocess.edge_cleaner import (
    build_simple_point_lut, prune_isolated_specks, refine_layer_edges_topology_safe,
    render_dual_backdrop_tile,
    solve_reference_matte,
)
from wt_live2d.postprocess.pixel_restorer import Layer, composite
from wt_live2d.schema.project import LayerManifest, LayerSpec, PostprocessReport
from wt_live2d.splitters.image_ops import chroma_key_to_rgba
from wt_live2d.splitters.source_parts import _fill_pinholes, rebuild_parts


def paint(coverage, ink, background):
    rgba = np.full((*coverage.shape, 4), 255, np.uint8)
    a = coverage[..., None]
    rgba[..., :3] = np.rint(a*ink + (1-a)*background)
    return rgba


def test_simple_points_and_thin_features():
    lut = build_simple_point_lut()
    assert lut.dtype == np.bool_ and lut.shape == (256,)
    assert not lut[0] and not lut[255]
    assert not lut[0b00011000] and not lut[0b10000001]
    assert lut[0b00001011] and lut[0b10000000]
    assert not lut[0b01011010]  # No axial background neighbour.
    rgba = np.zeros((100, 100, 4), np.uint8)
    a = rgba[..., 3]
    a[10:48, 10:60] = 255
    a[22, 30] = 0
    a[48:89, 30] = 255
    a[65, 3:90] = 255
    i = np.arange(10, 84)
    a[i, 93-i//4] = 255
    a[83, 73] = 95
    out, _ = refine_layer_edges_topology_safe(rgba)
    np.testing.assert_array_equal(out[..., 3], a)


def test_native_and_invalid():
    src = np.full((40, 40, 4), 255, np.uint8)
    src[0, :, 3] = 80
    a, rgb, meta = solve_reference_matte(src)
    np.testing.assert_array_equal(rgb, src[..., :3])
    np.testing.assert_array_equal(a, src[..., 3])
    assert meta["mode"] == "alpha" and meta["semi_alpha_pixels"] == 40
    src[0, :, 3] = 255
    src[:, :20, :3] = 32
    with pytest.raises(ValueError, match="uniform"):
        solve_reference_matte(src)


def test_half_body_and_enclosed_whites():
    y, x = np.ogrid[:140, :160]
    a = np.clip(x - 58.3 + y*.29, 0, 1) * (x < 121) * (y >= 20)
    ink = (42, 62, 94)
    src = paint(a, ink, 255)
    src[45:70, 70:100, :3] = 255
    src[94:, 70:100, :3] = 255
    alpha, color, meta = solve_reference_matte(src)
    assert meta["bottom_touched"] and meta["mode"] == "light_backdrop"
    assert meta["bg_rgb"] == [255]*3 and meta["semi_alpha_pixels"] > 100
    assert np.all(alpha[45:70, 70:100] == 255) and np.all(alpha[-1, 70:100] == 255)
    edge = (a > 0) & (a < 1)
    actual = alpha[edge, None]/255
    white = actual*color[edge] + (1-actual)*255
    dark = actual*color[edge] + (1-actual)*17
    assert np.abs(white-src[edge, :3]).mean() < .6
    assert np.abs(dark-paint(a, ink, 17)[edge, :3]).mean() < .6


def test_tinted_navy_diagonal_on_white():
    y, x = np.ogrid[:96, :96]
    coverage = np.clip(x-18-y*.25+.4, 0, 1)*(x < 80)*(y >= 8)*(y < 88)
    ink = (24, 40, 83)
    src = paint(coverage, ink, 255)
    rows = np.arange(12, 84, 4)
    cols = 18+rows//4
    src[rows, cols, 1] += np.resize([10, 12, 14], rows.size).astype(np.uint8)
    src[32:40, 48:55, :3] = [174, 184, 190]
    alpha, rgb, _ = solve_reference_matte(src)
    actual = alpha[rows, cols, None]/255
    np.testing.assert_allclose(actual, .4, atol=.035)
    dark = actual*rgb[rows, cols] + (1-actual)*17
    assert np.abs(dark-(.4*np.array(ink)+.6*17)).max() < 5
    assert (alpha[32:40, 48:55] == 255).all()
    np.testing.assert_array_equal(rgb[32:40, 48:55], src[32:40, 48:55, :3])


def test_silver_strands():
    a = np.zeros((100, 90))
    a[15:85, 21:24] = [.19, 1, .48]
    a[15:85, 57] = .26
    src = paint(a, (219, 226, 233), (0, 255, 0))
    alpha, rgb, meta = solve_reference_matte(src)
    assert meta["mode"] == "chroma_green"
    keyed = chroma_key_to_rgba(src[..., :3])
    for opacity, colors in ((alpha, rgb), (keyed[..., 3], keyed[..., :3])):
        np.testing.assert_allclose(opacity, 255*a, atol=2)
        strand = colors[a > 0].astype(int)
        assert (strand[:, 1] <= strand[:, 2]+2).all()
        assert np.abs(strand-(219, 226, 233)).mean() < 3


def test_opposing_ridge_and_faint_strand():
    a = np.zeros((64, 64))
    a[10:54, 14:17] = [.04, 1, .45]
    # The blue-tinted core cannot be recovered by assuming neutral grey.
    src = paint(a, (220, 203, 240), (0, 255, 0))
    keyed = chroma_key_to_rgba(src[..., :3])
    np.testing.assert_allclose(keyed[11:52, 16, 3], .45*255, atol=1)
    assert np.abs(keyed[11:52, 16, :3].astype(int)-(220, 203, 240)).max() <= 2
    assert (keyed[11:52, 14, 3] > 0).all()


def test_linear_fit_and_guard():
    y, x = np.ogrid[:160, :160]
    d = x-y*.39-26.1
    truth = np.mean([np.clip(d+.5+t*.39, 0, 1) for t in np.linspace(-.5, .5, 65)], axis=0)
    src = np.full((160, 160, 4), 92, np.uint8)
    src[..., 3] = (d > 0)*255
    out, info = refine_layer_edges_topology_safe(src)
    before = np.abs(src[..., 3]/255-truth).mean()
    assert np.abs(out[..., 3]/255-truth).mean() < before*.4
    assert info["coverage_adjusted"] > 100 and 0 < info["area_drift"] <= .005
    rejected, stats = refine_layer_edges_topology_safe(src, max_area_drift=0)
    assert stats["coverage_adjusted"] == 0
    np.testing.assert_array_equal(rejected, src)
    src[..., 3] = np.clip(128+d*25, 0, 255)
    soft, _ = refine_layer_edges_topology_safe(src)
    np.testing.assert_array_equal(soft, src)


@pytest.mark.parametrize("extreme", [0, 255])
def test_fringe(extreme):
    src = np.zeros((20, 40, 4), np.uint8)
    src[6:14, 4:35] = [125, 80, 160, 255]
    src[6:14, 15:21, :3] = 10 if extreme == 0 else 249
    src[6, 28, :3] = extreme
    src[5, [8, 18, 28], :] = [extreme]*3+[32]
    out, info = refine_layer_edges_topology_safe(src)
    assert info["fringe_candidates"] == 3 and info["fringe_repaired"] == 1
    src[5, 8, :3] = [125, 80, 160]
    np.testing.assert_array_equal(out, src)


def test_checker():
    src = np.zeros((4, 6, 4), np.uint8)
    src[1, 2] = [120, 180, 240, 128]
    tile = render_dual_backdrop_tile(src, (1, 1, 4, 3), checker_cell=4)
    assert tile.shape == (8, 26, 3)
    assert (tile[:4, :4] == [17, 21, 28]).all()
    assert (tile[:4, 14:18] == 240).all() and (tile[4:, 14:18] == 200).all()
    for x, bg in ((4, np.array([17, 21, 28])), (18, 200)):
        expected = np.rint((np.array([120, 180, 240])*128+bg*127)/255)
        assert (tile[:4, x:x+4] == expected).all()


def character():
    y, x = np.ogrid[:96, :96]
    a = np.clip(x-14.5, 0, 1)*(x < 84)*(y >= 8)*(y < 87)
    src = paint(a, (45, 60, 80), 255)
    layers = []
    for i, name in enumerate(("hair_back", "face_base", "mouth_cavity", "mouth_upper_lip",
                              "mouth_lower_lip", "sclera_l", "sclera_r", "iris_l", "iris_r",
                              "bangs_center")):
        spec = LayerSpec(id=f"{i:03}_{name}", name=name, image_path=name+".png", z_index=i)
        data = np.zeros_like(src)
        if i < 2:
            data[a > 0] = [45, 60, 80, 255]
        elif i == 9:
            data[15:30, 28:65] = [63, 38, 50, 255]
            data[30, 28:65] = [63, 38, 50, 175]
            data[31, 28:65] = [63, 38, 50, 62]
        else:
            left = 20+i*5
            data[55:60, left:left+5] = [90, 20, 30, 255]
        layers.append(Layer(spec, data))
    return layers, src


def test_rebuild_discards_split_layer_fringe():
    layers, src = character()
    olive = (113, 124, 32)
    bangs = layers[-1].rgba
    bangs[31, 28:65] = (*olive, 62)
    bangs[18:26, 66] = (148, 199, 241, 85)
    layers[0].rgba[20:26, 40:45, :3] = olive  # Hidden behind face and fringe.
    parts, _ = rebuild_parts(layers, src)
    for part in parts:
        pixels = part.rgba
        assert not np.any((pixels[..., 3] > 0) & (pixels[..., :3] == olive).all(2))
    fringe = next(p.rgba for p in parts if p.spec.name == "bangs_center")
    assert not fringe[31, 28:65, 3].any()
    assert not fringe[18:26, 66, 3].any()
    np.testing.assert_array_equal(fringe[30, 42], [45, 60, 80, 175])


def test_ear_mask_does_not_cut_a_seam_in_cool_hair():
    layers, src = character()
    for i, (name, left, right) in enumerate((("ear_r", 71, 77), ("side_hair_l", 17, 25),
                                              ("side_hair_r", 67, 82)), 10):
        spec = LayerSpec(id=f"{i:03}_{name}", name=name, image_path=name+".png", z_index=i)
        data = np.zeros_like(src)
        data[32:54, left:right, 3] = 255
        if name == "ear_r":
            data[38:48, left, 3] = 130
        layers.append(Layer(spec, data))
    src[32:54, 17:25, :3] = [160, 170, 220]
    src[32:54, 67:82, :3] = [210, 215, 240]
    src[49:53, 72:76, :3] = [240, 190, 170]
    parts, info = rebuild_parts(layers, src)
    assert info["cool_hair"]
    lock = next(p.rgba for p in parts if p.spec.name == "side_hair_r")
    assert (lock[38:48, 70:78, 3] == 255).all()
    assert not lock[49:53, 72:76, 3].any()
    np.testing.assert_array_equal(composite(parts, src)[38:48, 70:78], src[38:48, 70:78])


def test_rebuild_and_report(workspace):
    layers, src = character()
    Image.fromarray(src).save(workspace/"ref.png")
    for layer in layers:
        Image.fromarray(layer.rgba).save(workspace/layer.spec.image_path)
    manifest = LayerManifest(canvas_width=96, canvas_height=96, reference_image="ref.png",
                             layers=[layer.spec for layer in layers])
    path = workspace/"manifest.json"
    path.write_text(manifest.model_dump_json(), encoding="utf8")
    parts, info = rebuild_parts(layers, src)
    result = composite(parts, src)
    assert info["semi_alpha_layers"] >= 2
    assert abs(int(result[40, 15, 3])-128) <= 1
    dark = result[40, 15, :3]*.5 + 8.5
    assert np.abs(dark-[31, 38.5, 48.5]).max() <= 1
    by_name = {p.spec.name: p.rgba for p in parts}
    assert by_name["face_base"][24, 42, 3] == 255
    assert by_name["hair_back"][40, 42, 3] == 255
    assert (by_name["bangs_center"][30:32, 42, 3] == [175, 0]).all()
    report = run_refine_pipeline(path, workspace/"out", rebuild_source=True, build_psd=False)
    assert report.edge_quality == info["edge_defringe"] == report.reconstruction["edge_defringe"]


def test_regular_pipeline(scene, workspace):
    report = run_refine_pipeline(scene, workspace/"enabled", build_psd=False)
    layers = report.edge_quality["layers"]
    assert "bangs" in layers and "smile" not in layers and "shadow" not in layers
    old = report.model_dump(exclude={"edge_quality"})
    assert PostprocessReport.model_validate(old).edge_quality == {}
    disabled = run_refine_pipeline(scene, workspace/"disabled", enable_edge_refine=False, build_psd=False)
    assert disabled.edge_quality == {}


def test_large_image():
    y, x = np.ogrid[:1024, :1024]
    a = np.clip(x-100-y*.37, 0, 1)*(x < 940)*(y > 60)*(y < 940)
    src = paint(a, (85, 43, 54), 255)
    start = time.perf_counter()
    alpha, rgb, meta = solve_reference_matte(src)
    out, _ = refine_layer_edges_topology_safe(np.dstack((rgb, alpha)))
    elapsed = time.perf_counter()-start
    assert meta["semi_alpha_pixels"] > 750 and out.shape == src.shape
    assert elapsed < 5


def _add_part(layers, src, name):
    i = len(layers)
    spec = LayerSpec(id=f"{i:03}_{name}", name=name, image_path=name+".png", z_index=i)
    data = np.zeros_like(src)
    layers.append(Layer(spec, data))
    return data


def test_extra_background_reuses_light_edge_fit():
    coverage = np.zeros((64, 64))
    coverage[5:59, 5:59] = 1
    pocket = np.zeros_like(coverage, bool)
    pocket[22:42, 22:42] = True
    coverage[pocket] = 0
    coverage[22:42, 19:22] = [.75, .50, .25]
    ink = (35, 55, 75)
    src = paint(coverage, ink, 255)
    src[30, 22, :3] = [242, 243, 244]
    original = solve_reference_matte(src)
    for default, explicit in zip(original, solve_reference_matte(src, extra_bg=None)):
        np.testing.assert_equal(default, explicit)
    assert (original[0][pocket] == 255).all()
    alpha, rgb, _ = solve_reference_matte(src, extra_bg=pocket, edge_band=3)
    assert not alpha[pocket].any()
    np.testing.assert_allclose(alpha[32, 19:22], [191, 128, 64], atol=1)
    assert np.abs(rgb[32, 19:22].astype(int) - ink).max() <= 1
    with pytest.raises(ValueError, match="extra_bg"):
        solve_reference_matte(src, extra_bg=pocket[:-1])
    src[0, 0, 3] = 0
    np.testing.assert_array_equal(solve_reference_matte(src, extra_bg=pocket)[0], src[..., 3])


def test_enclosed_white_pockets_and_covered_whites():
    layers, src = character()
    arm = _add_part(layers, src, "arm_l_upper")
    arm[34:80, 16:38] = 255
    pockets = np.zeros(src.shape[:2], bool)
    pockets[38:46, 21:29] = True
    pockets[46:48, 29:31] = True  # diagonal contact is separate
    for layer in layers:
        layer.rgba[pockets] = 0
    arm[38:40, 21:29] = 255  # exactly 25% covered
    src[pockets] = 255
    layers[6].rgba.fill(0)
    layers[6].rgba[55:60, 73:78] = 255
    src[55:60, 45:50] = 255
    src[65:70, 22:27] = 255
    src[72:75, 22:25] = 255
    parts, info = rebuild_parts(layers, src)
    assert (info["enclosed_bg_pockets"], info["enclosed_bg_pixels"]) == (2, 68)
    assert all(not p.rgba[pockets, 3].any() for p in parts if p.spec.visible)
    by_name = {p.spec.name: p.rgba for p in parts}
    assert (by_name["sclera_l"][55:60, 45:50] == 255).all()
    assert (by_name["arm_l_upper"][65:70, 22:27] == 255).all()
    assert (by_name["arm_l_upper"][72:75, 22:25] == 255).all()


def test_inner_hair_below_waist_and_pinholes():
    layers, src = character()
    src[8:87, 16:84, :3] = [235, 175, 140]
    back, face = layers[0].rgba, layers[1].rgba
    back.fill(0)
    face.fill(0)
    face[20:40, 28:68] = 255
    torso = _add_part(layers, src, "torso_chest")
    torso[8:87, 15:84] = 255
    # Keep the torso below the individual front hair layers.
    layers.insert(1, layers.pop())
    back[10:33, 21:75] = 255
    back[70:76, 16:20] = 255
    torso[70:76, 16:20] = 0
    src[70:76, 16:20, :3] = [65, 85, 160]
    pocket = np.s_[60:66, 40:46]
    torso[pocket] = 0
    src[pocket] = 255
    crown = _add_part(layers, src, "hair_crown")
    crown[9:19, 26:70] = 255
    bangs = next(l.rgba for l in layers if l.spec.name == "bangs_center")
    bangs.fill(0)
    bangs[21:39, 39:57] = 255
    for name, x in (("side_hair_l", 28), ("side_hair_r", 58)):
        lock = _add_part(layers, src, name)
        lock[20:40, x:x+10] = 255
        src[20:40, x:x+10, :3] = [65, 85, 160]
        lock[33:35, x+3:x+5] = 0
    src[21:39, 39:57, :3] = [65, 85, 160]
    src[32:36, 50:53, :3] = [235, 175, 140]
    bangs[33:35, 43:45] = 0
    crown[12:14, 33:35] = 0
    back[18:20, 45:47] = 0
    parts, info = rebuild_parts(layers, src)
    assert info["cool_hair"] and info["enclosed_bg_pixels"] == 36
    alpha = {p.spec.name: p.rgba[..., 3] for p in parts}
    hair = alpha["hair_back"]
    assert cv2.connectedComponents((hair > 0).astype(np.uint8))[0] - 1 == 1
    assert (hair[65:76, 24:38] == 255).all() and (hair[70:76, 16:20] == 255).all()
    assert not hair[pocket].any() and not hair[:, :15].any()
    for name, y, x in (("hair_back", 18, 45), ("hair_crown", 12, 33),
                       ("bangs_center", 33, 43), ("side_hair_l", 33, 31),
                       ("side_hair_r", 33, 61)):
        assert (alpha[name][y:y+2, x:x+2] == 255).all(), name
    assert not alpha["bangs_center"][32:36, 50:53].any()


def test_owner_reassignment_and_unbacked_island():
    layers, src = character()
    src = np.pad(src, ((0, 140), (0, 140), (0, 0)), constant_values=255)
    for layer in layers:
        layer.rgba = np.pad(layer.rgba, ((0, 140), (0, 140), (0, 0)))
    src[100:220, 10:220] = [140, 85, 60, 255]
    arm = _add_part(layers, src, "arm_l_upper")
    host = _add_part(layers, src, "torso_chest")
    arm[100:220, 120:220] = 255
    arm[130:132, 40:43] = 255  # detached six-pixel speck
    arm[130:132, 80:120] = 255
    host[100:220, 10:120] = 255
    host[130:132, 40:43] = 0
    host[130:132, 80:83] = 0  # same size, but connected under the torso
    src[95:97, 150:153] = [140, 85, 60, 255]  # no neighbour and no backing
    parts, info = rebuild_parts(layers, src)
    by_name = {p.spec.name: p.rgba for p in parts}
    assert not by_name["arm_l_upper"][130:132, 40:43, 3].any()
    assert (by_name["torso_chest"][130:132, 40:43, 3] == 255).all()
    assert (by_name["arm_l_upper"][130:132, 80:83, 3] == 255).all()
    assert not by_name["torso_chest"][130:132, 80:83, 3].any()
    assert (by_name["arm_l_upper"][95:97, 150:153, 3] == 255).all()
    assert info["edge_defringe"]["specks_removed_pixels"] == 6
    assert info["enclosed_bg_pockets"] == info["enclosed_bg_pixels"] == 0
    np.testing.assert_array_equal(composite(parts, src)[..., 3], solve_reference_matte(src)[0])


def test_pinholes_require_whole_allowed_interior():
    mask = np.ones((18, 22), bool)
    mask[:2, :2] = False
    mask[2:4, 2:4] = False  # only diagonal contact with exterior
    mask[6:8, 6:8] = False
    mask[10:12, 10:13] = False
    allowed = np.ones_like(mask)
    allowed[6, 6] = False
    expected = mask.copy()
    expected[2:4, 2:4] = True
    _fill_pinholes(mask, allowed, 4)
    np.testing.assert_array_equal(mask, expected)


def test_warm_bangs_keep_face_open():
    layers, src = character()
    bangs = layers[-1].rgba
    bangs[20:23, 41:44] = 0
    src[20:23, 41:44, :3] = [235, 175, 140]
    parts, info = rebuild_parts(layers, src)
    assert not info["cool_hair"]
    fringe = next(p.rgba for p in parts if p.spec.name == "bangs_center")
    assert not fringe[20:23, 41:44, 3].any()
    face = next(p.rgba for p in parts if p.spec.name == "face_base")
    assert (face[20:23, 41:44, 3] == 255).all()
    np.testing.assert_array_equal(composite(parts, src)[20:23, 41:44], src[20:23, 41:44])


def test_post_prune_protects_entire_mixed_island():
    image = np.zeros((120, 120, 4), np.uint8)
    image[:100, :100] = 255
    image[110, 10:16] = 255
    image[110, 30:36] = 255
    protected = np.zeros(image.shape[:2], bool)
    protected[110, 12] = True
    out, stats = prune_isolated_specks(image, protected=protected, min_main_area=4000)
    assert stats == {"removed_components": 1, "removed_pixels": 6}
    assert (out[110, 10:16] == 255).all()
    assert not out[110, 30:36].any()
