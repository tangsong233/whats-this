import base64
from unittest.mock import Mock

import numpy as np
from google.genai.interactions import Interaction
from PIL import Image
import pytest
from pydantic import ValidationError

from wt_live2d.schema.split import CropBox
from wt_live2d.splitters import image_ops as ops
from wt_live2d.splitters.gemini_client import GeminiGenerationError, GoogleGenAIAdapter


@pytest.mark.parametrize("size", [.049, 2.51])
def test_bad_crop(size):
    with pytest.raises(ValidationError):
        CropBox(x_norm=0., y_norm=0., size_norm=size)


def test_bounds_and_roundtrip():
    source = np.zeros((1024, 512, 4), np.uint8)
    source[32:950, 70:400] = [13, 22, 77, 255]
    white = Image.new("RGB", (512, 1024), "white")
    white.paste((13, 22, 77), (70, 32, 400, 950))
    crops = ops.compute_auto_fit_crops(source)
    assert crops == ops.compute_auto_fit_crops(white)
    assert crops.head_crop.x_norm == 235 / 512
    assert ops.compute_crop_box(crops.upper_crop, 512, 1024)[0] < 0
    left, top, side = ops.compute_crop_box(crops.lower_crop, 512, 1024)
    assert top >= 0 and top <= 32 + .40 * 918  # waist is covered, not only the legs
    assert top + side >= 32 + 918 and abs(left + side / 2 - 235) <= 1
    src = np.random.default_rng(82).integers(0, 256, source.shape, dtype=np.uint8)
    box = ops.compute_crop_box(CropBox(x_norm=.5, y_norm=.5, size_norm=1.25), 512, 1024)
    assert box == (-384, -128, 1280)
    crop = ops.extract_square_crop(src, box, (1, 2, 3, 4))
    assert tuple(crop[127, 384]) == (1, 2, 3, 4)
    np.testing.assert_array_equal(crop[128:1152, 384:896], src)
    np.testing.assert_array_equal(ops.paste_crop_to_canvas(crop, box, 512, 1024), src)
    for box in [(-3, 50, 21), (504, 1012, 15), (0, -8, 47)]:
        x, y, size = box
        crop = ops.extract_square_crop(src, box, (0, 0, 0, 0))
        expected = np.zeros_like(src)
        region = np.s_[max(y, 0):y+size, max(x, 0):x+size]
        expected[region] = src[region]
        np.testing.assert_array_equal(ops.paste_crop_to_canvas(crop, box, 512, 1024), expected)


@pytest.mark.parametrize("key,bg,spill", [
    ("#00FF00", [0, 255, 0], [0, 127, 0]),
    ("#FF00FF", [255, 0, 255], [127, 0, 127]),
])
def test_chroma(key, bg, spill):
    rgb = np.full((16, 16, 3), bg, np.uint8)
    rgb[:3, :3] = 0
    rgb[6:8, :5] = 0
    rgb[7, 3] = spill
    out = ops.chroma_key_to_rgba(rgb, key)
    assert np.count_nonzero(out[..., 3]) == 10
    assert not out[:6].any()
    assert tuple(out[7, 3]) == (0, 0, 0, 128)


def test_alpha_mattes_and_hair():
    rgba = np.full((1, 4, 4), 222, np.uint8)
    rgba[..., 3] = [15, 16, 127, 255]
    clean = ops.clean_native_alpha(rgba)
    assert not clean[0, 0].any()
    np.testing.assert_array_equal(clean[:, 1:], rgba[:, 1:])
    rear = ops.build_rear_hair_reference(rgba, [clean], (1, 2, 3, 4))
    assert tuple(rear[0, 3]) == (1, 2, 3, 4)
    np.testing.assert_array_equal(rear[:, :3], rgba[:, :3])
    assert rgba[0, 3, 3] == 255
    rgb = np.array([[[255]*3, [0]*3, [90, 60, 30]]], np.uint8)
    for func, bg in [(ops.white_bg_shadow_to_rgba, 255), (ops.black_bg_highlight_to_rgba, 0)]:
        result = func(rgb)
        alpha = result[..., 3:] / 255
        assert not result[0, int(bg == 0)].any()
        np.testing.assert_allclose(result[..., :3] * alpha + bg * (1-alpha), rgb, atol=.5)


@pytest.mark.parametrize("convert,bg,noise,edge,real", [
    (ops.white_bg_shadow_to_rgba, 255, [254, 253], 252, [220, 210, 230]),
    (ops.black_bg_highlight_to_rgba, 0, [3, 4], 5, [90, 60, 30]),
])
def test_matte_noise(convert, bg, noise, edge, real):
    rgb = np.array([[[v] * 3 for v in [*noise, edge]] + [real]], dtype=np.uint8)
    result = convert(rgb)
    assert not result[0, :2].any()
    assert result[0, 2, 3] == abs(bg - edge)
    assert convert(rgb, noise_threshold=1)[0, 0, 3] == abs(bg - noise[0])
    alpha = result[0, 3, 3] / 255
    assert alpha > 0
    np.testing.assert_array_equal(np.rint(result[0, 3, :3] * alpha + bg * (1 - alpha)), real)


def test_sizes_and_sheet():
    assert ops.choose_api_image_size(2050) == "4K"
    assert ops.choose_api_image_size(4097, blend="multiply") == "2K"
    assert ops.choose_api_image_size(20, "8K") == "8K"
    assert ops.choose_aspect_ratio(1024, 1024) == "1:1"
    assert ops.choose_aspect_ratio(1600, 900) == "16:9"
    assert ops.choose_aspect_ratio(90, 210) == "9:16"
    assert ops.choose_aspect_ratio(100, 800) == "1:8"
    assert ops.choose_aspect_ratio(210, 90) == "21:9"
    keys = "ul u ur l c r dl d dr".split()
    sheet = ops.stitch_nine_view_sheet({k: Image.new("RGB", (4, 4), (i, 0, 0))
                                        for i, k in enumerate(keys)}, 4)
    assert sheet.size == (12, 12)
    np.testing.assert_array_equal(np.array(sheet)[::4, ::4, 0], np.arange(9).reshape(3, 3))


@pytest.fixture
def sdk(monkeypatch):
    factory = Mock()
    monkeypatch.setattr("google.genai.Client", factory)
    monkeypatch.setenv("GEMINI_API_KEY", "offline")
    adapter = GoogleGenAIAdapter(max_retries=1, backoff_seconds=0)
    factory.assert_called_once_with(api_key="offline", http_options={
        "api_version": "v1beta", "timeout": 300_000})
    return adapter, factory.return_value.interactions.create


def test_interaction_payloads(sdk):
    adapter, create = sdk
    box = CropBox(x_norm=.5, y_norm=.2, size_norm=.4)
    create.return_value = Interaction.model_validate({
        "status": "completed", "steps": [{"type": "model_output", "content": [
            {"type": "text", "text": box.model_dump_json()}]}]})
    assert adapter.plan_json("planner", "plan", b"abc", CropBox) == box
    image = dict(type="image", mime_type="image/png", data="YWJj")
    create.assert_called_once_with(
        model="planner", input=[image, dict(type="text", text="plan")],
        response_format=dict(type="text", mime_type="application/json",
                             schema=CropBox.model_json_schema()))
    create.return_value = Interaction.model_validate({
        "status": "completed", "steps": [{"type": "model_output", "content": [image]}]})
    assert adapter.generate_image("model", "draw", [b"abc"]) == b"abc"
    create.assert_called_with(
        model="model", input=[image, dict(type="text", text="draw")],
        response_modalities=["text", "image"], generation_config={"thinking_level": "medium"},
        response_format=dict(type="image", background="transparent", mime_type="image/png",
                             aspect_ratio="1:1", image_size="2K"))
    with pytest.raises(ValueError, match="thinking_level"):
        adapter.generate_image("model", "", [], thinking_level="low")
    assert create.call_count == 2


@pytest.mark.parametrize("status", ["failed", "cancelled", "incomplete", "completed"])
def test_errors(sdk, status):
    adapter, create = sdk
    create.return_value = {"status": status}
    with pytest.raises(GeminiGenerationError, match=status if status != "completed" else "no image"):
        adapter.generate_image("m", "", [])
    assert create.call_count == 2


def test_retry_and_step_fallback(sdk):
    adapter, create = sdk
    create.side_effect = [TimeoutError(), {"output_image": {"data": ""}, "steps": [
        {"type": "user_input", "content": [{"type": "image", "data": "YWJj"}]},
        {"type": "model_output", "content": [{"type": "image", "data": base64.b64encode(b"x")}]}]}]
    assert adapter.generate_image("m", "", [], transparent=False, thinking_level="high") == b"x"
    assert create.call_count == 2
    assert create.call_args.kwargs["response_format"]["background"] == "opaque"
