from io import BytesIO
import json
from unittest.mock import Mock
from pathlib import Path
import sys

import httpx
import numpy as np
from PIL import Image
from psd_tools import PSDImage
import pytest
from pydantic import ValidationError

from wt_live2d.cli import main
from wt_live2d.orchestrator.pipeline import (
    load_images, read_manifest, run_end_to_end_pipeline, run_refine_pipeline,
)
from wt_live2d.schema.split import SplitPlan
from wt_live2d.splitters import gemini_client as gc, nb3_splitter as nb
from wt_live2d.splitters.seethrough_adapter import _role, merge_hybrid_layers, run_seethrough_split


@pytest.fixture
def portrait(workspace):
    path = workspace / "source.png"
    Image.new("RGBA", (64, 96), (88, 54, 35, 255)).save(path)
    return path


class OfflineClient:
    def __init__(self, fail=()):
        self.calls = []
        self.fail = fail

    def generate_image(self, model, prompt, reference_images_png_bytes, **kwargs):
        refs = reference_images_png_bytes
        self.calls.append((model, prompt, refs, kwargs))
        if len(self.calls) in self.fail:
            raise RuntimeError("test failure")
        image = Image.open(BytesIO(refs[0])).convert("RGBA")
        image.putpixel((image.width // 2, image.height // 2), (len(self.calls), 44, 88, 255))
        buf = BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()


def subset(image, *keys):
    plan = nb.build_preset_plan(image)
    plan.layers_front_to_back = [p for p in plan.layers_front_to_back if p.id in keys]
    assert len(plan.layers_front_to_back) == len(keys)
    return plan


def test_preset_and_contract(portrait):
    plan = nb.plan_with_gemini(None, portrait)
    parts = plan.layers_front_to_back
    assert len(parts) == 59
    manifest = plan.to_layer_manifest(64, 96, portrait, {p.id: p.id + ".png" for p in parts})
    assert [s.id for s in manifest.layers] == [p.id for p in reversed(parts)]
    assert [s.z_index for s in manifest.layers] == list(range(59))
    roles = {p.id: (p.group, p.role) for p in parts}
    assert roles["007b_hair_crown"] == ("Head/Hair", "hair_front")
    assert roles["009_brow_l"] == ("Head/Eyes", "eye")
    assert roles["017_eye_hl_l"] == ("Head/Eyes", "highlight")
    assert roles["026_mouth_upper_lip"] == ("Head/Mouth", "mouth")
    assert roles["033_face_base"] == ("Head/Face", "face")
    assert roles["057_hair_back"] == ("Back", "hair_back")
    assert roles["008_shadow_bangs"][1] == "shadow"
    row = parts[0].model_dump()
    for invalid in [[], [row, row], [dict(row, id="../file")], [dict(row, group="a//b")]]:
        with pytest.raises(ValidationError):
            SplitPlan.model_validate(dict(plan.model_dump(), layers_front_to_back=invalid))


def test_dynamic_and_apose(portrait, workspace):
    class Dynamic(OfflineClient):
        def plan_json(self, model, prompt, image_png_bytes, schema_model):
            assert schema_model is SplitPlan and model == "gemini-4-neon"
            assert "focus eyes" in prompt
            assert Image.open(BytesIO(image_png_bytes)).size == (64, 96)
            data = subset(portrait, "017_eye_hl_l").model_dump()
            data["layers_front_to_back"][0]["blend_mode"] = "add"
            return data

    client = Dynamic()
    plan = nb.plan_with_gemini(client, portrait, mode="dynamic", intent="focus eyes")
    assert plan.layers_front_to_back[0].blend_mode == "linear_dodge"
    out = nb.convert_to_apose(client, portrait, workspace / "a.png")
    with Image.open(out) as image:
        assert image.size == (64, 96) and image.mode == "RGBA"
    assert not client.calls[0][3]["transparent"]


@pytest.mark.parametrize("name,role", [
    ("後ろ髪", "hair_back"), ("刘海", "hair_front"), ("前发", "hair_front"), ("后发", "hair_back"),
])
def test_hair_names(name, role):
    assert _role(name) == role


@pytest.fixture
def transparent_plan(portrait):
    plan = subset(portrait, "005_bangs_center")
    plan.layers_front_to_back[0].crop_source = "head_crop"
    crop = plan.recommended_crops.head_crop
    crop.x_norm, crop.y_norm, crop.size_norm = .5, .5, 1.
    image = Image.new("RGBA", (64, 96))
    image.putpixel((33, 48), (255, 0, 0, 128))
    image.save(portrait)
    return plan


@pytest.mark.parametrize("native,blend,transparent", [
    (False, "normal", False), (True, "normal", True), (True, "multiply", False),
    (True, "linear_dodge", False), (True, "screen", False),
])
def test_reference_background(portrait, workspace, transparent_plan, native, blend, transparent):
    transparent_plan.layers_front_to_back[0].blend_mode = blend
    client = OfflineClient()
    nb.run_nb3_split(client, portrait, transparent_plan, workspace, native_alpha=native)
    _, _, refs, options = client.calls[0]
    assert options["transparent"] is transparent
    with Image.open(BytesIO(refs[0])) as ref:
        bg = (0, 0, 0, 0) if transparent else (0, 255, 0, 255)
        assert ref.getpixel((48, 48)) == ref.getpixel((0, 48)) == bg
        assert ref.getpixel((49, 48)) == ((255, 0, 0, 128) if transparent else (128, 127, 0, 255))


def test_pose_and_views_background(portrait, workspace, transparent_plan):
    client = OfflineClient()
    nb.convert_to_apose(client, portrait, workspace / "pose.png", chroma_key_hex="#FF00FF")
    nb.generate_nine_view_sheet(client, portrait, transparent_plan.recommended_crops,
                                workspace, cell_size=32, chroma_key_hex="#FF00FF")
    assert len(client.calls) == 9
    for _, _, refs, options in client.calls:
        assert not options["transparent"]
        with Image.open(BytesIO(refs[0])) as ref:
            assert ref.getpixel((ref.width // 2, 48)) == (255, 0, 255, 255)


def test_partial_redraw_keeps_stale_rear(portrait, workspace):
    front, face, rear = "005_bangs_center", "033_face_base", "057_hair_back"
    plan = subset(portrait, front, face, rear)
    client = OfflineClient()
    assert nb.run_nb3_split(client, portrait, plan, workspace).generated_layers == [front, face, rear]
    old_ref = client.calls[-1][2][0]
    # Remove the previous occlusion so the rear reference hash changes.
    class ClearFront(OfflineClient):
        def generate_image(self, *args, **kwargs):
            data = super().generate_image(*args, **kwargs)
            with Image.open(BytesIO(data)) as image:
                buf = BytesIO()
                Image.new("RGBA", image.size).save(buf, format="PNG")
                return buf.getvalue()

    redraw = ClearFront()
    report = nb.run_nb3_split(redraw, portrait, plan, workspace, layer_ids=[front])
    assert len(redraw.calls) == 1 and report.generated_layers == [front]
    assert [s.id for s in read_manifest(report.manifest_path).layers] == [rear, face, front]
    assert nb.run_nb3_split(client, portrait, plan, workspace).generated_layers == [rear]
    assert client.calls[-1][2][0] != old_ref


def test_partial_first_run(portrait, workspace):
    plan = subset(portrait, "009_brow_l", "033_face_base")
    report = nb.run_nb3_split(OfflineClient(), portrait, plan, workspace, layer_ids=["009_brow_l"])
    assert [s.id for s in read_manifest(report.manifest_path).layers] == ["009_brow_l"]


def test_cache_and_rear(portrait, workspace):
    plan = subset(portrait, "005_bangs_center", "057_hair_back", "033_face_base")
    client = OfflineClient()
    report = nb.run_nb3_split(client, portrait, plan, workspace)
    assert report.generated_layers == ["005_bangs_center", "033_face_base", "057_hair_back"]
    assert len(client.calls) == 3
    ref = Image.open(BytesIO(client.calls[-1][2][0]))
    assert ref.getpixel((ref.width // 2, ref.height // 2)) == (0, 0, 0, 0)
    second = nb.run_nb3_split(client, portrait, plan, workspace)
    assert second.skipped_cached_layers == report.generated_layers and len(client.calls) == 3
    (workspace / "layers/033_face_base.png").write_bytes(b"damaged")
    repaired = nb.run_nb3_split(client, portrait, plan, workspace)
    assert repaired.generated_layers == ["033_face_base"]
    plan.layers_front_to_back[1].part_task += " no eyes"
    assert nb.run_nb3_split(client, portrait, plan, workspace).generated_layers == ["033_face_base"]
    assert len(client.calls) == 5
    nb.run_nb3_split(client, portrait, plan, workspace, remove_front_hair_for_back=False)
    assert len(client.calls) == 6
    ref = Image.open(BytesIO(client.calls[-1][2][0]))
    assert ref.getpixel((ref.width // 2, ref.height // 2)) == (88, 54, 35, 255)
    nb.run_nb3_split(client, portrait, plan, workspace, force=True, layer_ids=["033_face_base"])
    assert len(client.calls) == 7


def test_partial_failure_and_resume(portrait, workspace):
    plan = subset(portrait, "001_hat", "008_shadow_bangs", "017_eye_hl_l")
    client = OfflineClient([2])
    report = nb.run_nb3_split(client, portrait, plan, workspace, native_alpha=False)
    assert report.failed_layers == {"008_shadow_bangs": "test failure"}
    assert all(not opts["transparent"] for *_, opts in client.calls)
    assert len(read_manifest(report.manifest_path).layers) == 2
    assert nb.run_nb3_split(client, portrait, plan, workspace, native_alpha=False).generated_layers == [
        "008_shadow_bangs"]
    with pytest.raises(RuntimeError, match="test failure"):
        nb.run_nb3_split(OfflineClient([2]), portrait, plan, workspace, force=True, strict_fail=True)
    assert len(read_manifest(report.manifest_path).layers) == 1
    with pytest.raises(RuntimeError, match="test failure"):
        nb.run_nb3_split(OfflineClient([1, 2, 3]), portrait, plan, workspace, force=True)
    with pytest.raises(ValueError, match="unknown"):
        nb.run_nb3_split(client, portrait, plan, workspace, layer_ids=["unknown"])


def test_nine_views(portrait, workspace):
    crops = nb.build_preset_plan(portrait).recommended_crops
    client = OfflineClient()
    report = nb.generate_nine_view_sheet(client, portrait, crops, workspace, cell_size=32)
    assert [len(c[2]) for c in client.calls] == [1]*4 + [3]*4
    images = {k: Path(path).read_bytes() for k, path in report.views.items()}
    for i, key in enumerate("lrud"):
        assert client.calls[i][2] == [images["c"]]
        assert ("-30", "+30", "+20", "-20")[i] in client.calls[i][1]
    for i, (h, v) in enumerate(["lu", "ru", "ld", "rd"], start=4):
        assert client.calls[i][2] == [images["c"], images[h], images[v]]
    with Image.open(report.sheet_path) as image:
        assert image.size == (96, 96)
    nb.generate_nine_view_sheet(client, portrait, crops, workspace, cell_size=16)
    assert len(client.calls) == 8
    Path(report.views["ul"]).unlink()
    nb.generate_nine_view_sheet(client, portrait, crops, workspace)
    assert len(client.calls) == 9


def test_cli(portrait, workspace, monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    common = ["--image", str(portrait), "--out", str(workspace)]
    assert main(["plan", *common, "--mode", "preset"]) == 0
    path = workspace / "plan.json"
    assert len(SplitPlan.model_validate_json(path.read_bytes()).layers_front_to_back) == 59
    assert main(["plan", *common, "--mode", "dynamic"]) == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err
    assert main(["run", *common]) == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err
    client = OfflineClient()
    monkeypatch.setattr("wt_live2d.splitters.gemini_client.GoogleGenAIAdapter", lambda: client)
    args = ["split", *common, "--plan", str(path), "--layers", "009_brow_l"]
    assert main(args) == main(args) == 0
    assert len(client.calls) == 2
    assert [l.id for l in read_manifest(workspace / "manifest.json").layers] == ["009_brow_l"]
    assert main(["run", *common, "--apose", "--no-psd", "--no-face-clean",
                 "--no-edge-refine", "--max-shift", "0", "--nine-view", "--chroma-fallback"]) == 0
    assert (workspace / "nine_view/nine_view_sheet.png").is_file()
    assert (workspace / "postprocess_report.json").is_file()
    assert not (workspace / "model.psd").exists()


def test_real_export_and_full_resume(portrait, workspace):
    client = OfflineClient()
    report = run_end_to_end_pipeline(portrait, workspace, client=client)
    assert len(report.layers) == len(client.calls) == 59
    psd = PSDImage.open(report.psd_path)
    assert psd.size == (64, 96)
    layers = [s for s in psd.descendants() if not s.is_group()]
    plan = nb.build_preset_plan(portrait)
    assert [s.name for s in layers] == [p.name for p in reversed(plan.layers_front_to_back)]
    assert any(layer.topil().getbbox() for layer in layers)
    other = OfflineClient()
    resumed = nb.run_nb3_split(other, portrait, plan, workspace)
    assert len(resumed.skipped_cached_layers) == 59 and not other.calls


def test_refine_canvas_margin_gives_motion_headroom(scene, workspace):
    reference = np.asarray(Image.open(workspace / "ref.png").convert("RGBA"))
    report = run_refine_pipeline(scene, workspace, canvas_margin=0.05)
    pad_x, pad_y = round(112 * 0.05), round(96 * 0.05)
    assert report.canvas_margin_pixels == [pad_x, pad_y]
    psd = PSDImage.open(workspace / "model.psd")
    assert psd.size == (112 + 2 * pad_x, 96 + 2 * pad_y)
    padded = np.asarray(Image.open(workspace / "model_reference.png").convert("RGBA"))
    assert padded.shape == (96 + 2 * pad_y, 112 + 2 * pad_x, 4)
    assert np.array_equal(padded[pad_y:pad_y + 96, pad_x:pad_x + 112], reference)
    assert not padded[:pad_y, :, 3].any() and not padded[:, :pad_x, 3].any()
    layers = [s for s in psd.descendants() if not s.is_group()]
    assert all(s.bbox and s.bbox[0] >= 0 for s in layers)


def test_refine_without_margin_keeps_canvas(scene, workspace):
    report = run_refine_pipeline(scene, workspace)
    assert report.canvas_margin_pixels == []
    assert PSDImage.open(workspace / "model.psd").size == (112, 96)
    assert not (workspace / "model_reference.png").exists()


def test_reference_tracks_last_successful_psd(scene, workspace, monkeypatch):
    from wt_live2d.orchestrator import pipeline

    run_refine_pipeline(scene, workspace, canvas_margin=0.05)
    ref = workspace / "model_reference.png"
    previous = ref.read_bytes()
    run_refine_pipeline(scene, workspace, build_psd=False)
    assert ref.read_bytes() == previous
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "build_layered_psd", Mock(side_effect=RuntimeError("export failed")))
        with pytest.raises(RuntimeError, match="export failed"):
            run_refine_pipeline(scene, workspace, canvas_margin=0.1)
    assert ref.read_bytes() == previous
    run_refine_pipeline(scene, workspace)
    assert PSDImage.open(workspace / "model.psd").size == (112, 96)
    assert not ref.exists()


def test_negative_canvas_margin_rejected(scene, workspace):
    with pytest.raises(ValueError, match="canvas margin"):
        run_refine_pipeline(scene, workspace, canvas_margin=-0.1)


def test_external_bridge_and_hybrid(scene, workspace, monkeypatch):
    source = workspace / "ref.png"
    plan = nb.build_preset_plan(source)
    monkeypatch.delenv("SEETHROUGH_PYTHON", raising=False)
    with pytest.raises(RuntimeError, match="SEETHROUGH_PYTHON"):
        run_seethrough_split(source, plan, workspace)
    run_refine_pipeline(scene, workspace)
    script = workspace / "inference/scripts/inference_psd.py"
    script.parent.mkdir(parents=True)
    script.write_text(
        "import sys, shutil, pathlib\n"
        "assert sys.argv[1::2] == ['--input', '--output']\n"
        "assert pathlib.Path(sys.argv[2]).name == 'ref.png'\n"
        "shutil.copyfile('model.psd', sys.argv[4])\n", encoding="utf-8", newline="\n")
    monkeypatch.setenv("SEETHROUGH_PYTHON", sys.executable)
    monkeypatch.setenv("SEETHROUGH_REPO", str(workspace))
    monkeypatch.delenv("SEETHROUGH_ARGS", raising=False)
    result = run_seethrough_split(source, plan, workspace / "coarse")
    coarse, ref = load_images(result.manifest_path)
    assert len(coarse) == len(read_manifest(scene).layers)
    assert all(layer.rgba.shape == ref.shape for layer in coarse)
    assert any(layer.spec.group == "Head/Eyes" for layer in coarse)
    assert any(not layer.spec.visible for layer in coarse)
    base = read_manifest(result.manifest_path)
    base.layers[0].role = "body"
    base.layers[1].role = "eye"
    key = base.layers[0].id
    Path(result.manifest_path).write_text(base.model_dump_json(), encoding="utf-8")
    override = subset(source, "009_brow_l", "010_brow_r", "033_face_base")
    override.layers_front_to_back[-1].id = key
    fine = nb.run_nb3_split(OfflineClient(), source, override, workspace / "fine")
    merged = merge_hybrid_layers(result.manifest_path, fine.manifest_path, workspace / "merged")
    layers, _ = load_images(merged)
    assert layers[0].spec.id == key and layers[0].spec.role == "face"
    assert [s.spec.id for s in layers if s.spec.role == "eye"] == ["010_brow_r", "009_brow_l"]
    assert [s.spec.z_index for s in layers] == list(range(len(layers)))
    assert any("coarse" in s.spec.image_path for s in layers)


def test_cache_parameters_and_mattes(portrait, workspace):
    plan = subset(portrait, "033_face_base")
    part = plan.layers_front_to_back[0]
    client = OfflineClient()

    def split(**options):
        result = nb.run_nb3_split(client, portrait, plan, workspace, **options)
        assert result.generated_layers == [part.id]
        return load_images(result.manifest_path)[0][0].rgba

    split()
    part.api_image_size = "4K"
    split()
    assert client.calls[-1][3]["image_size"] == "4K"
    split(image_model="another-model")
    split(image_model="another-model", native_alpha=False)
    assert not client.calls[-1][3]["transparent"]
    Image.new("RGB", (64, 96), "white").save(portrait)
    split(image_model="another-model", native_alpha=False)
    part.blend_mode = "multiply"
    shadow = split()
    assert not client.calls[-1][3]["transparent"]
    assert np.count_nonzero(shadow[..., 3]) == 1
    Image.new("RGB", (64, 96), "black").save(portrait)
    for mode in ("linear_dodge", "screen"):
        part.blend_mode = mode
        light = split()
        assert not client.calls[-1][3]["transparent"]
        assert np.count_nonzero(light[..., 3]) == 1
    assert len(client.calls) == 8


def test_external_failure_cleanup(portrait, workspace, monkeypatch):
    plan = nb.build_preset_plan(portrait)
    monkeypatch.setenv("SEETHROUGH_REPO", str(workspace))
    monkeypatch.setenv("SEETHROUGH_PYTHON", str(workspace / "missing.exe"))
    with pytest.raises(RuntimeError, match="SEETHROUGH_REPO"):
        run_seethrough_split(portrait, plan, workspace)
    monkeypatch.setenv("SEETHROUGH_PYTHON", sys.executable)
    monkeypatch.setenv("SEETHROUGH_ARGS", '["--folder", "{out_dir}"]')
    script = workspace / "inference/scripts/inference_psd.py"
    script.parent.mkdir(parents=True)
    script.write_text("import sys, pathlib\nassert pathlib.Path(sys.argv[2]).is_dir()\n"
                      "raise SystemExit(7)\n", encoding="utf-8", newline="\n")
    with pytest.raises(RuntimeError, match="code 7"):
        run_seethrough_split(portrait, plan, workspace)
    assert not list(workspace.glob(".wt-*"))
    assert not (workspace / "manifest.json").exists()


@pytest.mark.parametrize("explicit,expected", [(True, True), (False, False), (None, True)])
def test_vertex_options(monkeypatch, explicit, expected):
    factory = Mock()
    monkeypatch.setattr(gc.genai, "Client", factory)
    monkeypatch.setenv("GEMINI_VERTEXAI", "YeS")
    client = gc.GoogleGenAIAdapter("offline", vertexai=explicit)
    opts = factory.call_args.kwargs
    assert opts.get("vertexai", False) is expected
    assert opts["http_options"] == {"timeout": 300000, "api_version": "v1beta1" if expected else "v1beta"}
    client.close()
    factory.return_value.close.assert_called_once()


@pytest.mark.parametrize("url", ["http://example.org", "ftp://localhost", "http://localhost.evil",
                                 "https://user@host", "https://host/?q=1", "http://[::1]#x",
                                 "http://", "https://host:bad", "http://evil\\@localhost"])
def test_reject_gateway(url):
    with pytest.raises(ValueError):
        gc.OpenAICompatPlannerAdapter(url)


def test_planner_payload_and_fallback(portrait):
    plan = subset(portrait, "033_face_base")
    requests = []

    def respond(request):
        assert request.headers["authorization"] == "Bearer offline"
        if request.method == "GET":
            assert request.url.path == "/v1/models"
            return httpx.Response(200, json={"data": [{"id": "vision"}, {"id": 3}]})
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(400, text="Unsupported response_format")
        content = [{"text": "```json\n"}, {"text": plan.model_dump_json() + "\n```"}]
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        adapter = gc.OpenAICompatPlannerAdapter("http://127.0.0.1:3425/v1/", "offline",
                                                max_retries=0, http_client=http)
        assert adapter.list_models() == ["vision"]
        with pytest.raises(ValueError):
            adapter.plan_json("vision", "plan", [], SplitPlan)
        assert adapter.plan_json("vision", "plan", [b"a", b"b"], SplitPlan) == plan
        with pytest.raises(NotImplementedError):
            adapter.generate_image()
        adapter.close()
        assert not http.is_closed
    first, second = requests
    assert first.pop("response_format") == {"type": "json_object"} and second == first
    assert first["temperature"] == 0 and first["max_tokens"] == 8192
    system, user = first["messages"]
    assert system["role"] == "system" and json.dumps(SplitPlan.model_json_schema()) in system["content"]
    assert user["role"] == "user"
    a, b, text = user["content"]
    assert [x["image_url"]["url"] for x in (a, b)] == ["data:image/png;base64,YQ==", "data:image/png;base64,Yg=="]
    assert text == {"type": "text", "text": "plan"}


@pytest.mark.parametrize("status,body,count", [(401, "", 1), (403, "", 1), (400, "", 1),
                                             (429, "", 3), (503, "", 3), (200, "not JSON", 3),
                                             (200, "{}", 3)])
def test_planner_failures(status, body, count, monkeypatch):
    delay = Mock()
    monkeypatch.setattr(gc.time, "sleep", delay)
    key = "test-secret"
    handler = Mock(side_effect=lambda req: httpx.Response(
        status, json={"choices": [{"message": {"content": body + key}}]}))
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = gc.OpenAICompatPlannerAdapter("http://[::1]/v1", key, http_client=http)
        with pytest.raises(gc.GeminiGenerationError) as error:
            client.plan_json("model", "text", b"image", SplitPlan)
        assert key not in str(error.value)
        assert handler.call_count == count
        assert [c.args[0] for c in delay.call_args_list] == [1, 2][:count-1]


def test_timeout_then_text(portrait):
    plan = subset(portrait, "033_face_base")
    content = "Here is the plan:\n" + plan.model_dump_json() + "\nDone"
    handler = Mock(side_effect=[httpx.ReadTimeout("offline"),
                                httpx.Response(200, json={"choices": [{"message": {"content": content}}]})])
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = gc.OpenAICompatPlannerAdapter("https://example.org", http_client=http, backoff_seconds=0)
        assert client.plan_json("model", "text", b"x", SplitPlan) == plan
        assert handler.call_count == 2


def test_composite_and_dynamic_pipeline(portrait, workspace):
    planner = Mock()
    planner.plan_json.return_value = subset(portrait, "033_face_base")
    images = OfflineClient()
    report = run_end_to_end_pipeline(portrait, workspace, client=images, planner_client=planner,
                                     mode="dynamic", build_psd=False)
    assert len(report.layers) == len(images.calls) == 1
    planner.plan_json.assert_called_once()
    planner.close.assert_not_called()
    gc.CompositeGeminiClient(planner, planner).close()
    planner.close.assert_called_once()
    with pytest.raises(ValueError):
        gc.CompositeGeminiClient(None).plan_json()
    with pytest.raises(ValueError):
        gc.CompositeGeminiClient(planner).generate_image()


def test_cli_compat(monkeypatch, portrait, workspace):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("WT_PLANNER_BACKEND", "openai_compat")
    monkeypatch.setenv("WT_PLANNER_BASE_URL", "http://localhost:3425/v1")
    monkeypatch.setenv("WT_PLANNER_API_KEY", "offline")
    monkeypatch.setenv("WT_PLANNER_MODEL", "preferred")
    monkeypatch.setenv("GEMINI_PLANNER_MODEL", "fallback")
    planner = Mock()
    planner.plan_json.return_value = subset(portrait, "033_face_base")
    factory = Mock(return_value=planner)
    monkeypatch.setattr(gc, "OpenAICompatPlannerAdapter", factory)
    common = ["--image", str(portrait), "--out", str(workspace), "--mode", "dynamic"]
    assert main(["plan", *common]) == 0
    factory.assert_called_once_with("http://localhost:3425/v1", "offline")
    assert planner.plan_json.call_args.args[0] == "preferred"
    for command, args, field, config in [
        ("qa", ["--visual-review"], "gemini_client", "config"),
        ("rig", ["--psd", "fake.psd", "--qa-visual-review"], "qa_client", "qa_config"),
    ]:
        stage = Mock()
        stage.return_value.exports = []
        monkeypatch.setattr(f"wt_live2d.cli.run_{command}_stage", stage)
        assert main([command, "--out", str(workspace), *args]) == 0
        assert stage.call_args.kwargs[field] is planner
        assert stage.call_args.kwargs[config].reviewer_model == "preferred"
    images = OfflineClient()
    monkeypatch.setattr(gc, "GoogleGenAIAdapter", lambda: images)
    assert main(["run", *common, "--no-psd"]) == 0
    assert len(images.calls) == 1 and planner.plan_json.call_count == 2
    assert planner.close.call_count == 4
