import base64
import json
from email import policy
from email.parser import BytesParser
from io import BytesIO

import httpx
from PIL import Image
import pytest

from wt_live2d.cli import main
from wt_live2d.splitters import gemini_client as gc
from wt_live2d.splitters.grid_pack import run_nb3_grid_split
from wt_live2d.splitters.nb3_splitter import build_preset_plan, run_nb3_split


ROOT = "http://127.0.0.1:8000"
OPENAI = gc.OpenAICompatImageAdapter
REST = gc.GeminiRestImageAdapter


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def response(kind, data=b"result", snake=False):
    if kind is OPENAI:
        return httpx.Response(200, json={"data": [{"b64_json": encoded(data)}]})
    inline, mime = ("inline_data", "mime_type") if snake else ("inlineData", "mimeType")
    parts = [{"text": "skip"}, {inline: {mime: "text/plain", "data": "ignore"}},
             {inline: {mime: "image/png", "data": encoded(data)}}]
    return httpx.Response(200, json={"candidates": [{}, {"content": {"parts": parts}}]})


@pytest.mark.parametrize("expected,ratios", [
    ("1024x1024", "1:1 other 0x10 123x0 1X1"),
    ("1536x1024", "3:2 4:3 5:4"),
    ("1024x1536", "2:3 3:4 4:5"),
    ("1792x1024", "16:9 2:1 21:9 4:1 8:1"),
    ("1024x1792", "9:16 1:2 1:4 1:8"),
    ("123x456", "123x456"),
])
def test_size(expected, ratios):
    for ratio in ratios.split():
        assert gc._aspect_to_openai_size(ratio) == expected


@pytest.mark.parametrize("count", [0, 1, 3])
def test_openai_requests(count):
    refs = [bytes([i]) for i in range(count)]
    fields = dict(model="nano3", prompt="draw", size="1536x1024", response_format="b64_json")

    def handler(req):
        assert req.headers["authorization"] == "Bearer test-key"
        if req.method == "GET":
            assert req.url.path == "/v1/models"
            return httpx.Response(200, json={"data": [{"id": "nano3"}]})
        assert req.method == "POST"
        if refs:
            assert req.url.path == "/v1/images/edits"
            header = "Content-Type: " + req.headers["content-type"] + "\r\n\r\n"
            msg = BytesParser(policy=policy.default).parsebytes(header.encode() + req.content)
            form, files = {}, []
            for part in msg.iter_parts():
                key = part.get_param("name", header="content-disposition")
                if part.get_filename():
                    files.append((key, part.get_filename(), part.get_content_type(), part.get_payload(decode=True)))
                else:
                    form[key] = part.get_content()
            assert form == dict(fields, n="1")
            assert files == [("image" if count == 1 else "image[]", f"ref_{i}.png", "image/png", ref)
                             for i, ref in enumerate(refs)]
        else:
            assert req.url.path == "/v1/images/generations"
            assert json.loads(req.content) == dict(fields, n=1)
        return response(OPENAI)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        adapter = OPENAI(ROOT + "/v1", "test-key", http_client=http)
        assert adapter.list_models() == ["nano3"]
        assert adapter.generate_image("nano3", "draw", refs, aspect_ratio="4:3") == b"result"
        adapter.close()
        assert not http.is_closed


@pytest.mark.parametrize("suffix,snake", [("", True), ("/v1", False), ("/v1beta", True)])
def test_rest_requests(suffix, snake):
    paths = []

    def handler(req):
        paths.append(req.url.path)
        assert req.headers["authorization"] == "Bearer test-key"
        assert req.headers["x-goog-api-key"] == "test-key"
        if req.method == "GET":
            if not suffix and len(paths) == 1:
                return httpx.Response(404)
            payload = {"data": [{"id": "m"}]} if suffix == "/v1" else {"models": [{"name": "models/m"}]}
            return httpx.Response(200, json=payload)
        assert req.method == "POST"
        assert json.loads(req.content) == {
            "contents": [{"role": "user", "parts": [
                {"inlineData": {"mimeType": "image/png", "data": "YQ=="}},
                {"inlineData": {"mimeType": "image/png", "data": "Yg=="}}, {"text": "draw"}]}],
            "generationConfig": {"responseModalities": ["IMAGE"],
                                 "imageConfig": {"aspectRatio": "3:4", "imageSize": "4K"}}}
        return response(REST, snake=snake)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        adapter = REST(ROOT + suffix + "/", "test-key", http_client=http)
        assert adapter.list_models() == ["m"]
        assert paths == ([suffix + "/models"] if suffix else ["/v1/models", "/v1beta/models"])
        assert adapter.generate_image("models/m", "draw", [b"a", b"b"],
                                      aspect_ratio="3:4", image_size="4K") == b"result"
        assert paths[-1] == "/v1beta/models/m:generateContent"


def test_model_path():
    with httpx.Client(transport=httpx.MockTransport(lambda r: pytest.fail("unexpected request"))) as http:
        adapter = REST(ROOT, http_client=http)
        for model in ("models/../foo", "a/b", "a..b", "%2f", "foo?x", "models/", "m\n"):
            with pytest.raises(ValueError):
                adapter.generate_image(model, "", [])


@pytest.mark.parametrize("kind", [OPENAI, REST])
def test_cooldown(kind):
    sleeps = []
    now = 0

    def handler(req):
        if req.method == "GET":
            return httpx.Response(200, json={"data": []})
        return response(kind)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        for bad in (-1, 301, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                kind(ROOT, http_client=http, min_interval_seconds=bad)
        adapter = kind(ROOT, http_client=http, clock=lambda: now, sleeper=sleeps.append)
        adapter.list_models()
        adapter.generate_image("m", "", [])
        assert not sleeps
        now = 3.25
        adapter.list_models()
        adapter.generate_image("m", "", [])
        assert sleeps == [11.75]
        with pytest.raises(NotImplementedError):
            adapter.plan_json()


@pytest.mark.parametrize("kind", [OPENAI, REST])
@pytest.mark.parametrize("status", [401, 403, 429, 500, 599, 400, 307, "timeout"])
def test_no_retry(kind, status):
    calls = []

    def handler(req):
        calls.append(req)
        if status == "timeout":
            raise httpx.ReadTimeout("secret")
        return httpx.Response(status, text="secret", headers={"location": ROOT})

    with httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True) as http:
        adapter = kind(ROOT, "secret", http_client=http)
        with pytest.raises(gc.GeminiGenerationError) as error:
            adapter.generate_image("m", "", [b"ref"])
        assert "secret" not in str(error.value)
        if status != "timeout":
            assert str(status) in str(error.value)
        if status in (400, 307, "timeout"):
            assert type(error.value) is gc.GeminiGenerationError
        else:
            assert isinstance(error.value, gc.FatalGenerationError)
            with pytest.raises(gc.FatalGenerationError):
                adapter.generate_image("m", "nine-view", [])
        assert len(calls) == 1


@pytest.mark.parametrize("url,expected_calls", [
    ("https://cdn.example/image?token=abc", 2), (ROOT + "/a", 2),
    ("http://cdn.example/a", 1), ("https://user:pass@cdn.example/a", 1), ("file:///a", 1),
])
def test_download(url, expected_calls):
    calls = []

    def handler(req):
        calls.append(req)
        if req.method == "POST":
            return httpx.Response(200, json={"data": [{"url": url}]})
        assert str(req.url) == url and "authorization" not in req.headers
        return httpx.Response(200, content=b"png")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        adapter = OPENAI(ROOT, "secret", http_client=http)
        if expected_calls == 2:
            assert adapter.generate_image("m", "", []) == b"png"
        else:
            with pytest.raises(gc.GeminiGenerationError):
                adapter.generate_image("m", "", [])
        assert len(calls) == expected_calls


@pytest.mark.parametrize("payload", [{"data": []}, {"data": [{"b64_json": "YQ==!"}]},
                                     {"data": [{"url": ROOT + "/large"}]}])
def test_invalid_images(payload):
    def handler(req):
        if req.method == "POST":
            return httpx.Response(200, json=payload)
        return httpx.Response(200, headers={"content-length": str(32 * 1024**2 + 1)})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(gc.GeminiGenerationError):
            OPENAI(ROOT, http_client=http).generate_image("m", "", [])


def sprite(background):
    image = Image.new("RGB", (144, 144), background)
    for x in range(12, 144, 24):
        for y in range(12, 144, 24):
            image.paste((220, 20, 40), (x - 6, y - 6, x + 6, y + 6))
    stream = BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


@pytest.fixture
def project(workspace, scene):
    source = workspace / "ref.png"
    return source, build_preset_plan(source), workspace / "out"


@pytest.mark.parametrize("grid", [False, True])
def test_partial_cache_and_alpha(project, grid):
    source, plan, root = project
    calls = []

    class Client:
        supports_native_alpha = False

        def generate_image(self, model, prompt, refs, **options):
            calls.append((prompt, options))
            if len(calls) > 1:
                raise gc.FatalGenerationError("HTTP 429")
            return sprite(plan.chroma_key_hex)

    run = run_nb3_grid_split if grid else run_nb3_split
    client = gc.CompositeGeminiClient(None, Client())
    assert not client.supports_native_alpha
    options = {} if grid else {"native_alpha": True}
    report = run(client, source, plan, root, **options)
    assert len(calls) == 2
    assert calls[0][1]["transparent"] is False
    assert set(report.failed_layers.values()) == {"HTTP 429"}
    assert json.loads((root / "split_report.json").read_bytes())["failed_layers"] == report.failed_layers
    for key in report.generated_layers:
        assert (root / "layers" / (key + ".png")).is_file()
    if grid:
        pack = root / "grid_pack"
        sheets = json.loads((pack / "grid_pack.json").read_bytes())["sheets"]
        assert len(sheets) >= 3
        assert report.generated_layers == [cell["id"] for cell in sheets[0]["cells"]]
        assert set(report.failed_layers) == {cell["id"] for cell in sheets[1]["cells"]}
        assert (pack / "generated" / sheets[0]["expected_filename"]).is_file()
        cache = pack / "grid_cache.json"
    else:
        first, second = plan.layers_front_to_back[:2]
        assert report.generated_layers == [first.id]
        assert list(report.failed_layers) == [second.id]
        assert plan.chroma_key_hex in calls[0][0]
        with Image.open(root / "layers" / (first.id + ".png")) as layer:
            assert layer.getchannel("A").getextrema() == (0, 255)
        cache = root / "split_cache.json"
    assert len(json.loads(cache.read_bytes())) == 1
    resumed = run(client, source, plan, root, **options)
    assert resumed.skipped_cached_layers == report.generated_layers
    assert len(calls) == 3 and calls[-1] == calls[1]


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("GEMINI_API_KEY", "GEMINI_IMAGE_MODEL", "WT_IMAGE_MODEL", "WT_IMAGE_BACKEND",
                 "WT_IMAGE_API_KEY", "WT_PLANNER_BACKEND", "WT_PLANNER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WT_IMAGE_BASE_URL", ROOT + "/v1")
    monkeypatch.setenv("WT_IMAGE_COOLDOWN_SECONDS", "0")


@pytest.mark.parametrize("backend,kind,model", [
    ("openai_images", OPENAI, "nano3"), ("gemini_rest", REST, "gemini-3.1-flash-image"),
])
def test_cli_grid(project, clean_env, monkeypatch, backend, kind, model):
    source, plan, root = project
    path = source.with_name("plan.json")
    path.write_bytes(plan.model_dump_json().encode())
    calls = []

    def handler(req):
        calls.append(req)
        if kind is OPENAI:
            assert req.url.path == "/v1/images/edits"
            assert b'name="model"\r\n\r\nnano3\r\n' in req.content
        else:
            assert req.url.path == f"/v1beta/models/{model}:generateContent"
        return response(kind, sprite(plan.chroma_key_hex))

    monkeypatch.setenv("WT_IMAGE_BACKEND", backend)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    assert main(["split", "--backend", "nb3-grid", "--image", str(source), "--plan", str(path),
                 "--out", str(root), "--layers", "009_brow_l,010_brow_r"]) == 0
    assert len(calls) == 1
    assert (root / "manifest.json").is_file()
    assert (root / "layers/009_brow_l.png").is_file()


def test_factories(clean_env, monkeypatch):
    instances = []

    class Google:
        def __init__(self):
            instances.append(self)

    monkeypatch.setattr(gc, "GoogleGenAIAdapter", Google)
    assert gc.image_model_from_env("default") == "default"
    assert isinstance(gc.build_gemini_client_from_env(), Google)
    assert len(instances) == 1
    monkeypatch.setenv("WT_IMAGE_MODEL", "override")
    monkeypatch.setenv("GEMINI_IMAGE_MODEL", "legacy")
    assert gc.image_model_from_env("default") == "legacy"
    monkeypatch.setenv("WT_PLANNER_BACKEND", "openai_compat")
    monkeypatch.setenv("WT_PLANNER_BASE_URL", ROOT + "/v1")
    for backend, kind in (("openai_images", OPENAI), ("gemini_rest", REST)):
        monkeypatch.setenv("WT_IMAGE_BACKEND", backend)
        assert gc.image_model_from_env("default") == "override"
        client = gc.build_gemini_client_from_env()
        try:
            assert isinstance(client.planner_client, gc.OpenAICompatPlannerAdapter)
            assert isinstance(client.image_client, kind)
            assert len(instances) == 1
        finally:
            client.close()
        assert client.image_client.client.is_closed
    monkeypatch.delenv("WT_IMAGE_MODEL")
    assert gc.image_model_from_env("default") == "legacy"
    monkeypatch.setenv("WT_IMAGE_BACKEND", "invalid")
    with pytest.raises(ValueError, match="WT_IMAGE_BACKEND"):
        gc.build_image_client_from_env()


def test_cli_preset_run(project, clean_env, monkeypatch):
    source, plan, root = project
    monkeypatch.setenv("WT_IMAGE_BACKEND", "gemini_rest")
    monkeypatch.setenv("WT_IMAGE_MODEL", "custom-image")
    calls = []
    png = sprite(plan.chroma_key_hex)

    def handler(req):
        calls.append(req.url.path)
        return response(REST, png)

    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    assert main(["run", "--image", str(source), "--out", str(root), "--no-psd",
                 "--no-edge-refine", "--no-face-clean"]) == 0
    assert calls == ["/v1beta/models/custom-image:generateContent"] * len(plan.layers_front_to_back)
    report = json.loads((root / "split_report.json").read_bytes())
    assert report["generated_layers"] == [part.id for part in plan.layers_front_to_back]


def test_fatal_before_reading_body():
    class BrokenStream(httpx.SyncByteStream):
        def __iter__(self):
            pytest.fail("should reject status before reading response body")

    def handler(req):
        return httpx.Response(429, stream=BrokenStream())

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(gc.FatalGenerationError, match="429"):
            REST(ROOT, http_client=http).generate_image("m", "", [])


def test_chunked_limit():
    class LargeStream(httpx.SyncByteStream):
        def __iter__(self):
            chunk = bytes(1024 * 1024)
            for _ in range(33):
                yield chunk
            pytest.fail("download did not stop at size limit")

    def handler(req):
        if req.method == "POST":
            return httpx.Response(200, json={"data": [{"url": ROOT + "/chunked"}]})
        return httpx.Response(200, stream=LargeStream())

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(gc.GeminiGenerationError, match="32 MiB"):
            OPENAI(ROOT, http_client=http).generate_image("m", "", [])
