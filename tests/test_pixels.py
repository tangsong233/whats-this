import numpy as np
import pytest

from wt_live2d.postprocess.edge_cleaner import clean_face_layer, refine_edges_with_matte
from wt_live2d.postprocess.pixel_restorer import Layer, composite, fill_seams, quality, restore_layers
from wt_live2d.schema.project import LayerSpec


def layer(value=100, **options):
    spec = LayerSpec(name="a", image_path="a.png", **({"id": "a", "z_index": 0} | options))
    return Layer(spec, np.full((16, 16, 4), [value]*3 + [255], np.uint8))


@pytest.mark.parametrize("mode,expected", [
    ("normal", 153), ("multiply", 60), ("screen", 193), ("linear_dodge", 253), ("overlay", 120)
])
def test_blend(mode, expected):
    base = layer()
    top = layer(153, blend_mode=mode)
    assert composite([base, top], base.rgba)[0, 0].tolist() == [expected]*3 + [255]
    base.rgba[..., 3] = 0
    top.rgba[..., 3] = 128
    assert composite([base, top], base.rgba)[0, 0].tolist() == [153]*3 + [128]


def test_partial_alpha_and_foreground():
    base, top = layer(0), layer(240)
    base.rgba[..., 3] = top.rgba[..., 3] = 128
    out = composite([base, top], base.rgba)
    assert out[0, 0].tolist() == [160, 160, 160, 192]
    ref = np.zeros_like(out)
    assert quality(out, ref)[0] == 0
    ref[0, 0] = [140, 160, 255, 255]
    mae, heat = quality(out, ref)
    assert mae == 115 / 3 and heat[0, 0].tolist() == [100, 0, 255]


@pytest.mark.parametrize("kwargs,reason", [
    (dict(visible=False), "hidden"),
    (dict(role="expression_alt"), "expression_alt"),
    (dict(is_expression_alt=True), "expression_alt"),
    (dict(opacity=0, restore_policy="keep"), "keep"),
    (dict(opacity=0, blend_mode="multiply"), "multiply"),
])
def test_invisible_skipped_layers_leave_no_mask(kwargs, reason):
    base, top = layer(), layer(120, id="top", z_index=1, **kwargs)
    ref = layer(110).rgba
    reports = restore_layers([top, base], ref)
    assert reports[0].skipped_reason == reason and reports[0].restored_pixels == 0
    assert np.all(top.rgba[..., :3] == 120)
    assert reports[1].restored_pixels == 14**2
    assert np.all(base.rgba[1:-1, 1:-1, :3] == 110)
    np.testing.assert_array_equal(composite([base, top], ref), base.rgba)


@pytest.mark.parametrize("kwargs,reason", [
    (dict(restore_policy="keep"), "keep"),
    (dict(blend_mode="multiply"), "multiply"),
    (dict(blend_mode="screen"), "screen"),
    (dict(blend_mode="linear_dodge"), "linear_dodge"),
])
def test_visible_skipped_layers_protect_base(kwargs, reason):
    base, top = layer(), layer(120, id="top", z_index=1, opacity=0.5, **kwargs)
    top.rgba[:, 8:, 3] = 0
    top.rgba[4, 12, 3] = 1
    original = top.rgba.copy()
    upper, lower = restore_layers([base, top], layer(110).rgba)
    assert upper.skipped_reason == reason
    assert not upper.aligned and upper.restored_pixels == 0
    np.testing.assert_array_equal(top.rgba, original)
    assert lower.occluded_protected_pixels == 8 * 14 + 9
    assert np.all(base.rgba[1:-1, 1:9, :3] == 100)
    assert base.rgba[4, 12, 0] == 100
    assert base.rgba[10, 12, 0] == 110


def test_restore_guards():
    base, top = layer(100, restore_policy="restore"), layer(id="top", restore_policy="align")
    top.rgba[..., 3] = 0
    top.rgba[4, 4, 3] = 1
    base.rgba[10, 10, 3] = 244
    alpha = base.rgba[..., 3].copy()
    ref = layer(110).rgba
    ref[2, 8, 3] = 244
    ref[2, 9, 0] = 111
    reports = restore_layers([base, top], ref, color_tolerance=10)
    assert reports[1].occluded_protected_pixels == 9
    assert np.all(base.rgba[3:6, 3:6, :3] == 100)
    assert np.all(base.rgba[9:12, 9:12, :3] == 100)
    assert np.all(base.rgba[2, 8:10, :3] == 100)
    assert base.rgba[2, 10, 0] == 110 and base.rgba[0, 10, 0] == 100
    np.testing.assert_array_equal(alpha, base.rgba[..., 3])


def test_alignment_thresholds():
    source = layer(100, restore_policy="align")
    ref = source.rgba.copy()
    source.rgba[0, 0, :3] = 150
    assert not restore_layers([source], ref)[0].aligned  # improvement < 0.5
    source.rgba[..., 3] = 0
    source.rgba[:8, :8, 3] = 220
    source.rgba[0, 0, 3] = 219
    source.rgba[:8, :8, 0] = np.arange(8)*20
    ref = np.roll(source.rgba, 3, axis=1)
    ref[..., 3] = 255
    assert not restore_layers([source], ref, max_shift=3)[0].aligned
    source.rgba[0, 0, 3] = 220
    row = restore_layers([source], ref, max_shift=3)[0]
    assert (row.dx, row.dy) == (3, 0)
    assert not source.rgba[:, :3].any()
    assert source.rgba[0, 3].tolist() == [0, 150, 150, 220]
    with pytest.raises(ValueError):
        restore_layers([source], ref, max_shift=-1)


@pytest.mark.parametrize("transparent", [True, False])
def test_soft_mattes(transparent):
    ref = layer(100).rgba
    if transparent:
        ref[0, :, 3] = 0
        ref[1, :, 3] = 128
        ref[8, 8, 3] = 128
    else:
        ref[0, :, :3] = 255
        ref[1, :, :3] = [255, 231, 245]
    target, alt = layer(), layer(id="alt", role="expression_alt")
    target.rgba[1, 0, 3] = 50
    counts = refine_edges_with_matte([target, alt], ref)
    assert counts == {"a": 31, "alt": 0}
    assert target.rgba[:3, 1, 3].tolist() == [0, 128, 255]
    assert target.rgba[8, 8, 3] == 255 and target.rgba[1, 0, 3] == 50
    assert np.all(alt.rgba[..., 3] == 255)


@pytest.mark.parametrize("color", [[248, 224, 212], [240, 238, 235]])
def test_white_matte_preserves_light_interior(color):
    ref = layer(255).rgba
    ref[2:14, 2:14, :3] = color
    target = layer()
    target.rgba[0, 0, 3] = 90
    refine_edges_with_matte([target], ref)
    assert np.all(target.rgba[5:11, 5:11, 3] == 255)
    assert target.rgba[0, 0, 3] == 0


def test_face_no_eyes():
    face = layer().rgba
    face[7, 8, :3] = 255
    face[1, 3, :3] = 0
    cleaned, stats = clean_face_layer(face, [])
    assert stats["eye_pixels"] == 0 and cleaned[7, 8, 0] == 100
    assert cleaned[1, 3, 0] == 0
    np.testing.assert_array_equal(cleaned[..., 3], face[..., 3])


def test_fill_seams_paints_enclosed_gap_from_reference():
    body = layer(100)
    body.rgba[6:10, 7:9, 3] = 0
    ref = layer(100).rgba.copy()
    ref[6:10, 7:9] = [40, 40, 40, 255]
    assert fill_seams([body], ref) == {"a": 8}
    assert np.all(body.rgba[6:10, 7:9] == [40, 40, 40, 255])
    assert body.rgba[0, 0].tolist() == [100, 100, 100, 255]


def test_fill_seams_skips_white_reference_gaps():
    body = layer(100)
    body.rgba[6:10, 7:9, 3] = 0
    assert fill_seams([body], layer(255).rgba) == {}
    assert not body.rgba[6:10, 7:9, 3].any()


def test_fill_seams_skips_gaps_open_to_the_canvas_edge():
    body = layer(100)
    body.rgba[:, 7:9, 3] = 0
    ref = layer(100).rgba.copy()
    ref[:, 7:9] = [40, 40, 40, 255]
    assert fill_seams([body], ref) == {}
    assert not body.rgba[:, 7:9, 3].any()


def test_fill_seams_gives_gap_to_touching_layer():
    back, front = layer(100, id="back", z_index=0), layer(120, id="front", z_index=1)
    back.rgba[4:12, 5:11, 3] = 0
    front.rgba[4:12, 5:11, :] = 120
    front.rgba[6:10, 7:9, 3] = 0
    ref = layer(100).rgba.copy()
    ref[6:10, 7:9] = [40, 40, 40, 255]
    assert fill_seams([back, front], ref) == {"front": 8}
    assert np.all(front.rgba[6:10, 7:9] == [40, 40, 40, 255])
    assert not back.rgba[6:10, 7:9, 3].any()
