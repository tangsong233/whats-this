import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from wt_live2d.postprocess.pixel_restorer import Layer, composite
from wt_live2d.qa.detail import inspect_details
from wt_live2d.rigging.auto_rigger import bind_parts, reconstruction_for, PSD2LiveError
from wt_live2d.rigging.roles import classification
from wt_live2d.schema.project import LayerSpec
from wt_live2d.schema.qa import PoseMetric
from wt_live2d.splitters.source_parts import rebuild_parts, _foreground


def fixture_layers():
    src = np.full((80, 80, 4), 255, np.uint8)
    src[6:74, 6:74, :3] = [248, 203, 183]
    src[30:35, 18:26, :3] = [35, 60, 80]
    layers = []
    for i, name in enumerate(("hair_back", "face_base", "mouth_cavity", "mouth_upper_lip",
                              "mouth_lower_lip", "sclera_l", "sclera_r", "iris_l", "iris_r",
                              "pupil_l")):
        spec = LayerSpec(id=f"{i:03}_{name}", name=name, image_path=name+".png", z_index=i)
        data = np.zeros_like(src)
        x = 54 if name.endswith("_r") else 18
        if i < 2:
            data[6:74, 6:74] = [190, 70, 45, 255]
        elif name.startswith("mouth"):
            data[53:57, 34:46] = [110, 0, 0, 255]
        else:
            data[30:35, x:x+8] = [8, 10, 30, 255]
        layers.append(Layer(spec, data))
    return layers, src


def test_rebuild_preserves_source_and_interior():
    layers, src = fixture_layers()
    parts, info = rebuild_parts(layers, src)
    assert info["retired"] == ["009_pupil_l"]
    assert not parts[2].spec.visible and parts[2].rgba[..., 3].any()
    render = composite(parts, src)
    np.testing.assert_array_equal(render[6:74, 6:74], src[6:74, 6:74])
    assert render[0, 0, 3] == 0


@pytest.mark.parametrize("case", ["empty", "custom", "protected", "duplicate", "alternative"])
def test_invalid_masks_fail_before_mutation(case):
    layers, src = fixture_layers()
    if case == "empty":
        layers[2].rgba[:] = 0
    elif case == "custom":
        layers[-1].spec.id = "user_badge"
    elif case == "protected":
        layers[-1].spec.restore_policy = "keep"
    elif case == "duplicate":
        layers[-1].spec.name = layers[0].spec.name
    else:
        layers[-1].spec.is_expression_alt = True
    before = layers[0].rgba.copy()
    with pytest.raises(ValueError):
        rebuild_parts(layers, src)
    np.testing.assert_array_equal(before, layers[0].rgba)


def test_background():
    a = np.full((70, 70, 4), 255, np.uint8)
    a[..., :3] = 16
    with pytest.raises(ValueError):
        _foreground(a)
    a[0, :, 3] = 0
    assert not _foreground(a)[0].any()


def test_stale_psd(workspace):
    p = workspace/"model.psd"
    p.write_bytes(b"changed")
    (workspace/"postprocess_report.json").write_text(json.dumps(
        dict(reconstruction=dict(parts={"a": "001_face_base"}, psd_sha256="invalid"))))
    with pytest.raises(ValueError, match="PSD changed"):
        reconstruction_for(p)


def test_binding_checks_side_and_identity():
    assert classification("044_arm_r_upper")["part"] == "sleeve"
    layer = dict(id="iris#1", name="left eye", role="irides", side="right")
    client = SimpleNamespace(overview=lambda **kw: SimpleNamespace(data={"layers": {"items": [layer]}}),
                             apply_edits=lambda *args, **kw: None)
    info = {"parts": {"left eye": "021_iris_l"}}
    with pytest.raises(PSD2LiveError):
        bind_parts(client, info)
    layer["side"] = "left"
    assert bind_parts(client, info) == 1


@pytest.mark.parametrize("mode", ["correct", "frozen", "drift"])
def test_detail_motion_and_identity(workspace, mode):
    regions = dict(face=[5, 5, 75, 75], eye=[15, 15, 65, 32], mouth=[30, 45, 50, 60])
    src = Image.new("RGB", (80, 80), "white")
    src.save(workspace/"source.png")
    metrics = []
    for name, key in [("neutral", None), ("blink", "eye"), ("smile_open", "mouth")]:
        im = src.copy()
        if mode == "drift" or (key and mode != "frozen"):
            im.paste("black", tuple(regions[key or "face"]))
        p = workspace/(name+".png")
        im.save(p)
        metrics.append(PoseMetric(pose_name=name, image_path=str(p), width=80, height=80,
                                  alpha_ratio=1., interior_hole_pixels=0, interior_hole_ratio=0.,
                                  border_clip_ratio=0., passed=True))
    inspect_details(metrics, regions, workspace/"source.png", workspace/"result.png")
    assert metrics[0].passed == (mode != "drift")
    assert all(m.passed for m in metrics) == (mode == "correct")


def test_rebuild_v8_sleeves_crown_backing_and_backhair():
    h, w = 220, 140
    src = np.full((h, w, 4), 255, np.uint8)
    # Cool lavender hair across head & lower long back locks, warm face, dark blazer & sleeves
    src[10:70, 35:105, :3] = [195, 200, 240]
    src[26:66, 50:90, :3] = [248, 203, 183]
    src[26:40, 50:90, :3] = [195, 200, 240]  # bangs over forehead
    src[70:145, 32:108, :3] = [30, 35, 55]   # blazer torso & sleeves
    src[105:175, 20:36, :3] = [190, 196, 238]  # left lower back hair
    src[105:175, 104:120, :3] = [190, 196, 238]  # right lower back hair
    src[44:48, 56:64, :3] = [30, 50, 80]
    src[44:48, 76:84, :3] = [30, 50, 80]

    def make(idx, name, mask, fill=(0, 0, 0, 255)):
        spec = LayerSpec(id=f"{idx:03}_{name}", name=name, image_path=name + ".png", z_index=idx)
        data = np.zeros_like(src)
        data[mask] = fill
        return Layer(spec, data)

    m = lambda y1, y2, x1, x2: (
        (np.arange(h)[:, None] >= y1) & (np.arange(h)[:, None] < y2)
        & (np.arange(w)[None, :] >= x1) & (np.arange(w)[None, :] < x2)
    )
    layers = [
        make(0, "hair_back", m(12, 72, 36, 104)),
        make(1, "arm_l_upper", m(72, 130, 32, 46)),
        make(2, "arm_r_upper", m(72, 130, 94, 108)),
        make(3, "outer_front", m(70, 132, 32, 108)),
        make(4, "face_base", m(26, 66, 50, 90)),
        make(5, "mouth_cavity", m(55, 59, 65, 75), (120, 30, 30, 255)),
        make(6, "mouth_lower_lip", m(57, 59, 66, 74)),
        make(7, "mouth_upper_lip", m(55, 57, 66, 74)),
        make(8, "sclera_l", m(44, 48, 56, 64)),
        make(9, "sclera_r", m(44, 48, 76, 84)),
        make(10, "iris_l", m(44, 48, 58, 62)),
        make(11, "iris_r", m(44, 48, 78, 82)),
        make(12, "hair_crown", m(10, 30, 35, 105)),
        make(13, "side_hair_l", m(16, 68, 35, 62), (0, 0, 0, 255)),  # raw black hidden RGB under bangs
        make(14, "side_hair_r", m(16, 68, 78, 105), (0, 0, 0, 255)),
        make(15, "bangs_center", m(18, 40, 58, 82)),
    ]
    parts, info = rebuild_parts(layers, src)
    by_name = {p.spec.name: p.rgba for p in parts}
    assert info["cool_hair"] is True
    # 1) outer_front cedes sleeves to arm layers while keeping blazer torso
    assert not (by_name["outer_front"][100, 32:43, 3] > 0).any()
    assert not (by_name["outer_front"][100, 97:108, 3] > 0).any()
    assert (by_name["outer_front"][100, 55:85, 3] == 255).all()
    # 2) hair_crown extends downward behind bangs (y=30..39)
    assert by_name["hair_crown"][35, 70, 3] == 255
    # 3) side_hair hidden overlap pixels under bangs are filled from hair, not left (0, 0, 0)
    sl = by_name["side_hair_l"]
    assert sl[25, 60, 3] == 255 and int(sl[25, 60, :3].min()) > 150
    # 4) hair_back bridges across shoulders behind blazer (y=88) connecting upper & lower locks
    assert by_name["hair_back"][88, 70, 3] == 255
