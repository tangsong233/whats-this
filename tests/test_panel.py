import base64
from html.parser import HTMLParser
from contextlib import contextmanager
from io import BytesIO
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import re
from pathlib import Path
from threading import Event, Thread
import time
from uuid import uuid4

import httpx
from PIL import Image
from psd_tools import PSDImage
from pydantic import ValidationError
import pytest

from test_grid_and_hybrid import sprite
from test_psd2live_mcp import service
from test_qa import Reviewer, pose
from test_split_pipeline import OfflineClient
from wt_live2d.cli import main
from wt_live2d.panel import launcher
from wt_live2d.panel.jobs import (
    Options, PanelRuntimeConfig, PanelState, PSD2LiveError, SessionClient, qa_config,
)
from wt_live2d.panel.server import create_panel_server
from wt_live2d.rigging import psd2live_mcp


@pytest.fixture(autouse=True)
def isolate_panel_env(monkeypatch):
    for name in ("WT_IMAGE_BACKEND", "WT_IMAGE_BASE_URL", "WT_IMAGE_API_KEY", "WT_IMAGE_MODEL",
                 "WT_IMAGE_COOLDOWN_SECONDS", "WT_PLANNER_BACKEND", "WT_PLANNER_BASE_URL", "WT_PLANNER_API_KEY", "WT_PLANNER_MODEL",
                 "GEMINI_API_KEY", "GEMINI_VERTEXAI", "GEMINI_PLANNER_MODEL", "GEMINI_IMAGE_MODEL",
                 "PSD2LIVE_MCP_ENDPOINT", "PSD2LIVE_MCP_TOKEN", "SEETHROUGH_PYTHON", "SEETHROUGH_REPO"):
        monkeypatch.delenv(name, raising=False)


@contextmanager
def studio(workspace, adapter, *, state=None):
    state = state or PanelState(workspace / "projects", gemini_factory=lambda cfg: adapter)
    with create_panel_server(port=0, state=state) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False,
                              headers={"X-WT-Panel": "1"}, timeout=10) as api:
                yield api
        finally:
            server.shutdown()
            thread.join(2)
            assert not thread.is_alive()


@pytest.fixture
def panel(workspace):
    with studio(workspace, OfflineClient()) as api:
        yield api


PROJECT = "/api/projects/studio"


def create(api):
    assert api.post("/api/projects", json={"project_id": "studio"}).status_code == 201


def upload(api, path):
    response = api.post(PROJECT + "/source", content=path.read_bytes(), headers={"Content-Type": "image/png"})
    assert response.status_code == 200
    with Image.open(path) as image:
        assert (response.json()["width"], response.json()["height"]) == image.size


def run(api, action, expected="completed", **options):
    response = api.post(PROJECT + "/jobs", json=dict(action=action, options=options))
    assert response.status_code == 202, response.text
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job = api.get("/api/jobs/" + response.json()["job_id"]).raise_for_status().json()
        if job["finished_at"]:
            assert job["status"] == expected, job["error"]
            assert job["finished_at"].endswith("+08:00") and job["logs"]
            if expected == "completed":
                assert job["progress"] == 100
            return job
        time.sleep(.04)
    pytest.fail("job timed out")


def test_launcher_reuses_panel(panel, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "invalid")
    opened = []
    assert launcher.launch_studio(port=panel.base_url.port, open_browser=opened.append,
                                  server_factory=lambda *a, **kw: pytest.fail("duplicate bind")) == 0
    assert opened == [str(panel.base_url).rstrip("/") + "/"]


def test_launcher_foreign_listener(workspace):
    requests = []

    class Foreign(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'["projects_root"]')

    errors = []
    root = workspace / "nested" / "projects"
    with HTTPServer(("127.0.0.1", 0), Foreign) as other:
        thread = Thread(target=other.serve_forever, args=(0.02,))
        thread.start()
        try:
            for _ in range(2):
                assert launcher.launch_studio(port=other.server_port, projects_root=root,
                                              notify_error=errors.append, open_browser=pytest.fail) == 1
        finally:
            other.shutdown()
            thread.join(2)
    assert requests == ["/api/health"] * 4
    raw = (root.parent / "panel_launcher.log").read_bytes()
    assert raw.startswith(b"[") and b"\r" not in raw
    lines = raw.decode("utf-8").splitlines()
    assert len(lines) == len(errors) == 2
    for line, error in zip(lines, errors):
        assert str(other.server_port) in error and line.endswith("+08:00] " + error)


def test_launcher_bind_race(monkeypatch):
    results = iter([False, True])
    monkeypatch.setattr(launcher, "panel_healthy", lambda host, port: next(results))

    def occupied(host, port, *, projects_root):
        raise OSError("occupied")

    opened = []
    assert launcher.launch_studio(server_factory=occupied, open_browser=opened.append,
                                  notify_error=pytest.fail) == 0
    assert opened == ["http://127.0.0.1:8780/"]


def test_launcher_and_shutdown(workspace):
    opened = Event()
    urls, results, servers = [], [], []

    def factory(*args, **kwargs):
        servers.append(create_panel_server(*args, **kwargs))
        return servers[0]

    def browser(url):
        urls.append(url)
        opened.set()

    def launch():
        results.append(launcher.launch_studio(port=0, projects_root=workspace / "projects",
                                              server_factory=factory, open_browser=browser))

    thread = Thread(target=launch, daemon=True)
    thread.start()
    assert opened.wait(5)
    server = servers[0]
    try:
        assert urls == [f"http://127.0.0.1:{server.server_port}/"]
        with httpx.Client(base_url=urls[0], trust_env=False) as api:
            assert api.post("/api/shutdown").status_code == 403
            api.headers["X-WT-Panel"] = "1"
            assert api.post("/api/shutdown", headers={"Origin": "null"}).status_code == 403
            assert not server.state.stopping
            with api.stream("GET", "/api/events") as stream:
                lines = stream.iter_lines()
                assert next(lines) == "event: snapshot"
                response = api.post("/api/shutdown", json={})
                assert response.status_code == 200 and response.json() == {"stopping": True}
                list(lines)  # SSE must reach EOF without a client disconnect.
        thread.join(3)
        assert not thread.is_alive() and results == [0]
        assert server.state.stopping and server.fileno() == -1
    finally:
        if thread.is_alive():
            server.shutdown()
            thread.join(2)


def test_launcher_assets():
    tools = Path(__file__).resolve().parents[1] / "tools"
    entry = tools / "launch_panel.pyw"
    compile(entry.read_bytes(), str(entry), "exec")
    with Image.open(tools / "wt_live2d_studio.ico") as icon:
        assert icon.format == "ICO"
        sizes = {(n, n) for n in (16, 32, 48, 64, 128, 256)}
        assert sizes <= icon.ico.sizes()
        for size in sizes:
            assert icon.ico.getimage(size).size == size


def test_studio_startup_discovery(workspace, monkeypatch):
    url = "http://localhost:12345/mcp"
    token = uuid4().hex
    monkeypatch.setattr(psd2live_mcp, "discover_local_psd2live_mcp", lambda: (url, token))
    state = PanelState(workspace)
    assert state.config.psd2live_token == token
    assert state.config.psd2live_endpoint == url
    settings = workspace / ".studio_settings.json"
    assert not settings.exists()
    saved = "http://127.0.0.1:4567/mcp"
    state.configure({"psd2live_endpoint": saved})
    assert token not in settings.read_text(encoding="utf-8")
    assert "psd2live_token" not in json.loads(settings.read_bytes())
    assert PanelState(workspace).config.psd2live_endpoint == saved
    assert PanelState(workspace, load_env=False).config.psd2live_token is None
    monkeypatch.setenv("PSD2LIVE_MCP_ENDPOINT", saved)
    assert PanelState(workspace / "env").config.psd2live_endpoint == saved


def test_discover_route(workspace, monkeypatch, service):
    state = PanelState(workspace, load_env=False)
    route = "/api/discover/psd2live"
    with studio(workspace, None, state=state) as api:
        request = api.build_request("POST", route)
        del request.headers["X-WT-Panel"]
        assert api.send(request).status_code == 403
        assert api.post(route, headers={"Origin": "https://example.org"}).status_code == 403
        missing = api.post(route).json()
        assert missing["found"] is False and missing["probe"] is None
        assert "未检测到" in missing["error"]
        monkeypatch.setattr(psd2live_mcp, "discover_local_psd2live_mcp", lambda: (service.url, service.token))
        result = api.post(route).json()
        assert result["found"] is True and result["error"] is None
        assert result["probe"]["ok"] and result["probe"]["mode"] == service.mode
        assert result["config"]["psd2live_token_set"]
        assert service.token not in json.dumps(result)
        stored = (workspace / ".studio_settings.json").read_text(encoding="utf-8")
        assert json.loads(stored)["psd2live_endpoint"] == service.url
        assert service.token not in stored and "psd2live_token" not in stored


def test_studio_shell(panel):
    with pytest.raises(SystemExit) as result:
        main(["panel", "--help"])
    assert result.value.code == 0
    for path, marker in [("/", "wt-live2d Studio"), ("/static/app.js", "EventSource"),
                         ("/static/styles.css", "light-dark(")]:
        r = panel.get(path)
        assert r.status_code == 200 and marker in r.text
        assert "innerHTML" not in r.text and "onclick=" not in r.text
        assert r.headers["X-Content-Type-Options"] == "nosniff"
        assert r.headers["Referrer-Policy"] == "no-referrer"
        assert "script-src 'self'" in r.headers["Content-Security-Policy"]
        assert "'unsafe-inline'" not in r.headers["Content-Security-Policy"]
    assert panel.get("/static/server.py").status_code == 404
    ids, tabs, fields_by_id = [], [], {}

    class Elements(HTMLParser):
        form = None

        def handle_endtag(self, tag):
            if tag == "form":
                self.form = None

        def handle_starttag(self, tag, attrs):
            fields = dict(attrs)
            if tag == "form":
                self.form = fields["id"]
            if "id" in fields:
                ids.append(fields["id"])
                fields_by_id[fields["id"]] = fields
            if fields.get("role") == "tab":
                assert fields.get("aria-selected") == ("false" if tabs else "true")
                tabs.append(fields["aria-controls"])
            if tag == "button":
                if fields.get("id") in {"shutdown", "probePlanner", "probeImage", "discoverMcp"}:
                    assert self.form == "config" and fields.get("type") == "button"
                submit = fields.get("id") == "run" or (
                    self.form in {"newForm", "config"} and "data-close" not in fields and "aria-pressed" not in fields
                    and fields.get("id") not in {"shutdown", "probePlanner", "probeImage", "discoverMcp"}
                )
                assert fields.get("type") == ("submit" if submit else "button")
            assert not any(k.startswith("on") or k == "style" for k in fields)
            if tag == "script":
                assert fields["src"] == "/static/app.js" and fields["type"] == "module"
            if tag == "dialog":
                assert fields["closedby"] == "any" and "aria-modal" not in fields

    Elements().feed(panel.get("/").text)
    assert {"gridBar", "gridPreset", "exportGrid", "gridZip", "importGridMany", "unpackSeethrough",
            "gridFiles", "seethroughPsd", "baseStatus", "gridStatus", "gridSheets"} <= set(ids)
    assert fields_by_id["discoverMcp"]["type"] == "button"
    assert {"shutdown", "probePlanner", "plannerProbeStatus", "plannerModels", "compatPlanner",
            "probeImage", "imageProbeStatus", "imageModels", "compatImage",
            "flowBar", "exportPack", "packZip", "bulkDrop", "importMany", "importMatte", "importPlacement"} <= set(ids)
    assert {"nineFlow", "nineSlots", "nineFiles", "importNineSheet", "importNineMany", "nineStatus", "nine"} <= set(ids)
    html = panel.get("/").text
    for name in ("gemini_vertexai", "planner_backend", "planner_base_url", "planner_api_key",
                 "image_backend", "image_base_url", "image_api_key", "image_model",
                 "image_cooldown_seconds", "clear_image_key", "clear_planner_key", "planner_model", "seethrough_python", "seethrough_repo", "grid_preset",
                 "min_visual_score", "canvas_margin", "fail_on_export_warnings"):
        assert f'name="{name}"' in html
    assert fields_by_id["imageKey"]["type"] == "password"
    assert fields_by_id["imageKey"]["name"] == "image_api_key"
    assert {"hidden", "disabled"} <= fields_by_id["compatImage"].keys()
    assert fields_by_id["plannerKey"]["type"] == "password"
    assert fields_by_id["plannerKey"]["name"] == "planner_api_key"
    assert len(set(ids)) == len(ids)
    assert len(tabs) == 5 and set(tabs) <= set(ids)
    css = panel.get("/static/styles.css").text
    underline = re.search(r"\[role=tab\]\[aria-selected=true\]::after\s*\{([^}]*)\}", css)
    assert underline and "border-block-end: 3px solid currentColor" in underline[1]
    assert "background" not in underline[1]
    references = re.findall(r"\$\('([\w-]+)'\)", panel.get("/static/app.js").text)
    assert references and set(references) <= set(ids)
    for method in ("POST", "PUT", "DELETE"):
        request = panel.build_request(method, "/api/config", json={})
        del request.headers["X-WT-Panel"]
        assert panel.send(request).status_code == 403
        for origin in ("https://example.invalid", "http://localhost:8780.example.invalid", "null"):
            assert panel.request(method, "/api/config", headers={"Origin": origin}, json={}).status_code == 403


def test_config(panel, workspace):
    secrets = dict(gemini_api_key=uuid4().hex, psd2live_token=uuid4().hex)
    saved = panel.post("/api/config", json=secrets, headers={"Origin": "http://localhost:8780"})
    assert saved.status_code == 200
    blank = panel.post("/api/config", json={"gemini_api_key": "  ", "psd2live_token": ""})
    for key, value in secrets.items():
        assert blank.json()[key + "_prefix"] == value[:6] + "..."
        for response in (saved, blank, panel.get("/api/config"), panel.get("/api/health")):
            assert value not in response.text
    settings = workspace / "projects/.studio_settings.json"
    assert list(settings.parent.iterdir()) == [settings]
    assert json.loads(settings.read_bytes()) == PanelRuntimeConfig().model_dump()
    cleared = panel.post("/api/config", json=dict(clear_gemini_key=True, clear_psd2live_token=True)).json()
    assert not cleared["gemini_api_key_set"] and not cleared["psd2live_token_set"]
    assert not panel.post("/api/probe/psd2live").json()["ok"]
    assert panel.post("/api/config", json={"gemini_api_key": "xyz"}).json()["gemini_api_key_prefix"] == ""


def test_paths_and_upload(panel, workspace):
    for name in ("", "..", "a..b", "/root", "a/b", "a\\b", ".dot", "x" * 65, "NUL"):
        assert panel.post("/api/projects", json={"project_id": name}).status_code == 400
    create(panel)
    root = workspace / "projects/studio"
    (root / ".private").write_bytes(b"private")
    (root.parent / "outside").write_bytes(b"outside")
    for path in ("%2e%2e/outside", "..%5coutside", "%2foutside", "C%3A%5Coutside", ".private", "a%3Ab"):
        assert panel.get(PROJECT + "/files/" + path).status_code in (400, 403, 404)
    assert panel.post(PROJECT + "/psd", content=b"invalid").status_code == 400
    assert panel.post(PROJECT + "/source", content=b"bad", headers={"Content-Type": "image/png"}).status_code == 400
    raw = pose(workspace).read_bytes()
    binary = {"Content-Type": "application/octet-stream"}
    assert panel.post(PROJECT + "/source", content=raw, headers=binary).status_code == 200
    assert panel.post(PROJECT + "/source", content=raw[:24], headers=binary).status_code == 400
    assert panel.post(PROJECT + "/source", json={"base64": base64.b64encode(raw).decode()}).status_code == 200
    assert panel.put(PROJECT + "/plan", json={}).status_code == 400
    assert run(panel, "refine", expected="failed")["error"]


def test_full_http_pipeline(workspace, service):
    fake = OfflineClient()
    with studio(workspace, fake) as api:
        create(api)
        source = pose(workspace)
        service.png = source.read_bytes()
        upload(api, source)
        run(api, "plan", mode="preset")
        snapshot = lambda: api.get(PROJECT + "/state").raise_for_status().json()
        plan = snapshot()["plan"]
        assert len(plan["layers_front_to_back"]) == len(snapshot()["layers"]) == 59
        plan["recommended_crops"]["head_crop"]["x_norm"] = .47
        assert api.put(PROJECT + "/plan", json=plan).status_code == 200
        assert snapshot()["plan"] == plan
        run(api, "split", nine_view=True)
        state = snapshot()
        assert all(layer["status"] == "ready" for layer in state["layers"])
        assert api.get(state["layers"][0]["thumbnail_url"]).content.startswith(b"\x89PNG")
        assert api.get(PROJECT + "/files/nine_view/nine_view_sheet.png").status_code == 200
        key = state["layers"][0]["id"]
        count = len(fake.calls)
        run(api, "split", layer_ids=[key])
        assert len(fake.calls) == count + 1
        assert snapshot()["split_report"]["generated_layers"] == [key]
        run(api, "refine")
        result = api.get(PROJECT + "/files/model.psd?download=1")
        assert "attachment" in result.headers["Content-Disposition"]
        assert result.content.startswith(b"8BPS")
        root = workspace / "projects/studio"
        assert result.content == (root / "model.psd").read_bytes()
        with Image.open(source) as image:
            assert PSDImage.open(root / "model.psd").size == image.size
        for side in ("before", "after"):
            assert api.get(PROJECT + f"/files/heatmap_{side}.png").content.startswith(b"\x89PNG")
        assert api.post(PROJECT + "/psd", content=result.content).status_code == 200
        config = dict(psd2live_endpoint=service.url, psd2live_token=service.token)
        assert api.post("/api/config", json=config).status_code == 200
        probe = api.post("/api/probe/psd2live").json()
        assert probe["ok"] and probe["reachable"] and probe["mode"] == service.mode
        assert service.token not in json.dumps(probe)
        run(api, "rig", psd_source="input", export_targets=["moc3", "cmo3"], qa=True)
        rig = snapshot()["rig_report"]
        assert rig["nine_view_attached"] and Path(rig["psd_path"]).name == "input.psd"
        assert all(Path(item["output_path"]).is_file() for item in rig["exports"])
        run(api, "qa")
        qa = snapshot()["qa_report"]
        assert qa["passed"] and len(qa["rounds"][0]["pose_metrics"]) == 9
        assert qa["allow_export_warnings"] is True
        run(api, "qa", fail_on_export_warnings=True, expected="failed")
        strict = snapshot()["qa_report"]
        assert strict["allow_export_warnings"] is False and not strict["passed"]
        assert strict["rounds"][0]["export_warnings"] and not strict["rounds"][0]["export_errors"]
        assert "Export warnings: fail QA" in (root / "qa_report.html").read_text(encoding="utf-8")
        for name in ("qa_contact_sheet.png", "qa_report.html"):
            assert api.get(PROJECT + "/files/" + name).status_code == 200
        html = api.get(PROJECT + "/files/qa_report.html").text
        assert "<style>" not in html and "/static/styles.css" in html
        original = api.get(PROJECT + "/files/qa_report.html?download=1").content
        assert original == (root / "qa_report.html").read_bytes()
        run(api, "run", rig=True, qa=True)
        assert Path(snapshot()["rig_report"]["psd_path"]).name == "model.psd"


def test_exclusive_and_sse(workspace):
    busy, release = Event(), Event()

    class Slow(OfflineClient):
        def generate_image(self, *args, **kwargs):
            busy.set()
            assert release.wait(8)
            return super().generate_image(*args, **kwargs)

    with studio(workspace, Slow()) as api:
        create(api)
        upload(api, pose(workspace))
        run(api, "plan")
        key = api.get(PROJECT + "/state").json()["layers"][0]["id"]
        stream = HTTPConnection("127.0.0.1", api.base_url.port, timeout=3)
        stream.request("GET", "/api/events")
        response = stream.getresponse()
        assert response.getheader("Content-Type") == "text/event-stream; charset=utf-8"
        assert response.readline() == b"event: snapshot\n"
        response.readline()
        response.readline()
        try:
            job = api.post(PROJECT + "/jobs", json=dict(action="split", layer_ids=[key]))
            assert job.status_code == 202 and busy.wait(4)
            assert api.post("/api/shutdown").status_code == 409
            assert response.readline() == b"event: job_update\n"
            assert json.loads(response.readline()[6:])["job_id"] == job.json()["job_id"]
            assert api.post(PROJECT + "/jobs", json={"action": "plan"}).status_code == 409
        finally:
            release.set()
        assert response.readline() == b"\n"
        assert response.readline() == b"event: log\n"
        deadline = time.monotonic() + 5
        while api.get("/api/health").json()["active_job"]:
            assert time.monotonic() < deadline
            time.sleep(.02)
    assert b"completed" in response.read()
    stream.close()


def test_failure_redaction(workspace):
    key, token = uuid4().hex, uuid4().hex

    class Broken:
        def generate_image(self, *args, **kwargs):
            raise RuntimeError(f"rejected {key} and {token}")

    with studio(workspace, Broken()) as api:
        create(api)
        upload(api, pose(workspace))
        api.post("/api/config", json=dict(gemini_api_key=key, psd2live_token=token)).raise_for_status()
        run(api, "plan")
        layer = api.get(PROJECT + "/state").json()["layers"][0]["id"]
        failed = run(api, "split", expected="failed", layer_ids=[layer])
        assert "rejected" in failed["error"]
        for response in (api.get(PROJECT + "/state"), api.get("/api/jobs"),
                         api.get(PROJECT + "/files/split_report.json")):
            assert response.status_code == 200
            assert key not in response.text and token not in response.text


def test_4k_download(panel, workspace):
    create(panel)
    source = workspace / "wide.png"
    Image.new("RGBA", (4096, 256), "blue").save(source)
    upload(panel, source)
    run(panel, "plan")
    plan = panel.get(PROJECT + "/state").json()["plan"]
    layer = next(p for p in plan["layers_front_to_back"] if p["crop_source"] == "full_body")
    run(panel, "split", layer_ids=[layer["id"]])
    run(panel, "refine", max_shift=0)
    layers = panel.get(PROJECT + "/state").json()["layers"]
    ready = next(p for p in layers if p["status"] == "ready")
    with Image.open(BytesIO(panel.get(ready["thumbnail_url"]).content)) as thumb:
        assert max(thumb.size) == 384
    with Image.open(BytesIO(panel.get(ready["url"]).content)) as original:
        assert original.size == (4096, 256)
    result = panel.get(PROJECT + "/files/model.psd?download=1").raise_for_status()
    assert PSDImage.open(BytesIO(result.content)).size == (4096, 256)
    run(panel, "refine", max_shift=0, canvas_margin=0.05)
    padded = panel.get(PROJECT + "/files/model.psd?download=1").raise_for_status()
    assert PSDImage.open(BytesIO(padded.content)).size == (4506, 282)


def test_dynamic_planning(workspace):
    class Planner(OfflineClient):
        def plan_json(self, model, prompt, png, schema):
            assert model == "offline-planner" and "independent bangs" in prompt
            assert png.startswith(b"\x89PNG") and schema.__name__ == "SplitPlan"
            return self.plan

    client = Planner()
    with studio(workspace, client) as api:
        create(api)
        upload(api, pose(workspace))
        api.post("/api/config", json={"gemini_planner_model": "offline-planner"}).raise_for_status()
        run(api, "plan")
        client.plan = api.get(PROJECT + "/state").json()["plan"]
        client.plan["layers_front_to_back"] = client.plan["layers_front_to_back"][:2]
        run(api, "plan", mode="dynamic", intent="independent bangs")
        assert api.get(PROJECT + "/state").json()["plan"] == client.plan


def test_injected_probe_failure(workspace):
    token = uuid4().hex
    closed = Event()

    class Probe:
        def initialize(self):
            return "core"

        def overview(self):
            raise RuntimeError("unavailable " + token)

        def close(self):
            closed.set()

    def connect(cfg, *, timeout_seconds):
        assert cfg.psd2live_token == token and timeout_seconds == 3
        return Probe()

    state = PanelState(workspace, mcp_client_factory=connect)
    state.configure({"psd2live_token": token})
    result = state.probe_psd2live()
    assert result["reachable"] and not result["ok"] and closed.is_set()
    assert "unavailable" in result["error"] and token not in json.dumps(result)


def test_planner_config_and_probe(workspace):
    secrets = dict(gemini_api_key=uuid4().hex, planner_api_key=uuid4().hex, psd2live_token=uuid4().hex)
    transient = uuid4().hex
    calls = []

    class Gateway:
        def __init__(self, cfg):
            self.cfg = cfg

        def list_models(self):
            if self.cfg.planner_api_key == transient:
                raise RuntimeError("probe failed " + transient + " ".join(secrets.values()))
            return [self.cfg.planner_api_key] + [f"model-{i}" for i in range(301)]

        def close(self):
            calls.append(self.cfg)

    state = PanelState(workspace / "projects", planner_factory=Gateway)
    with studio(workspace, None, state=state) as api:
        create(api)
        route = "/api/probe/planner"
        assert api.post(route).json()["error"] == "未配置 Gemini API 密钥"
        saved = api.post("/api/config", json=dict(secrets, gemini_vertexai=True)).raise_for_status()
        assert saved.json()["planner_api_key_prefix"] == secrets["planner_api_key"][:6] + "..."
        assert api.post(route).json() == dict(ok=True, backend="gemini", vertexai=True, count=1,
                                              models=[saved.json()["gemini_planner_model"]], error=None)
        for secret in secrets.values():
            assert secret not in saved.text
            assert api.post("/api/config", json={"planner_model": secret}).status_code == 400
            assert api.post(PROJECT + "/jobs", json=dict(action="plan", intent=secret)).status_code == 400
        for url in ("http://example.invalid/v1", "https://user:pw@example.invalid", "https://host/?key=x"):
            for path in (route, "/api/config"):
                assert api.post(path, json={"planner_base_url": url}).status_code == 400
        overrides = dict(planner_backend="openai_compat", planner_base_url="https://example.invalid/v1/")
        result = api.post(route, json=overrides).raise_for_status().json()
        assert result["ok"] and result["count"] == 302 and len(result["models"]) == 300
        assert calls[0].planner_api_key == secrets["planner_api_key"]
        assert result["base_url"] == calls[0].planner_base_url == "https://example.invalid/v1"
        failed = api.post(route, json=dict(overrides, planner_api_key=transient)).raise_for_status().json()
        assert not failed["ok"] and "probe failed" in failed["error"] and len(calls) == 2
        for secret in [transient, *secrets.values()]:
            assert secret not in json.dumps([failed, result])
        assert api.get("/api/config").json() == saved.json()
        assert api.post("/api/config", json=dict(clear_planner_key=True)).json()["planner_api_key_set"] is False


def test_compat_planning_review_and_run(workspace, service, monkeypatch):
    images = OfflineClient()
    reviewer = Reviewer(9, 9, 9, 9)
    closed = []
    plans = []

    class Planner:
        def plan_json(self, model, prompt, png, schema):
            assert model == "offline-compat"
            if schema.__name__ == "SplitPlan":
                plans.append(prompt)
                return plan
            return reviewer.plan_json(model, prompt, png, schema)

        def close(self):
            closed.append("planner")

    def google(*, api_key, vertexai):
        assert vertexai and api_key == key
        images.close = lambda: closed.append("google")
        return images

    key = uuid4().hex
    monkeypatch.setattr("wt_live2d.panel.jobs.GoogleGenAIAdapter", google)
    state = PanelState(workspace / "projects", planner_factory=lambda cfg: Planner())
    with studio(workspace, None, state=state) as api:
        create(api)
        source = pose(workspace)
        service.png = source.read_bytes()
        upload(api, source)
        config = dict(planner_backend="openai_compat", planner_model="offline-compat",
                      psd2live_endpoint=service.url, psd2live_token=service.token)
        assert not api.post("/api/config", json=config).raise_for_status().json()["gemini_api_key_set"]
        run(api, "plan")
        plan = api.get(PROJECT + "/state").json()["plan"]
        plan["layers_front_to_back"] = plan["layers_front_to_back"][:2]
        run(api, "plan", mode="dynamic")
        assert api.post(PROJECT + "/psd", content=b"8BPSmock").status_code == 200
        run(api, "rig", qa=True, use_visual_review=True)
        run(api, "qa", use_visual_review=True)
        assert len(reviewer.requests) == 2 and closed == ["planner"] * 3 and not images.calls
        rejected = run(api, "qa", expected="failed", use_visual_review=True, min_visual_score=9.5)
        assert "QA FAIL" in rejected["error"] and len(reviewer.requests) == 3
        saved = api.get(PROJECT + "/state").json()["qa_report"]
        assert saved["use_visual_review"] and saved["min_visual_score"] == 9.5
        assert closed == ["planner"] * 4
        api.post("/api/config", json=dict(gemini_api_key=key, gemini_vertexai=True)).raise_for_status()
        run(api, "run", mode="dynamic", rig=True, qa=True, use_visual_review=True)
        assert len(plans) == 2 and len(images.calls) == 2 and len(reviewer.requests) == 4
        assert closed.count("google") == 1 and closed.count("planner") == 6


def test_panel_reference_selection(scene, workspace):
    from wt_live2d.orchestrator.pipeline import run_refine_pipeline
    from wt_live2d.panel.jobs import qa_reference

    source = workspace / "source.png"
    source.write_bytes((workspace / "ref.png").read_bytes())
    model = workspace / "model.psd"
    ref = workspace / "model_reference.png"
    run_refine_pipeline(scene, workspace, canvas_margin=0.05)
    assert qa_reference(workspace, model) == ref
    assert qa_reference(workspace, workspace / "input.psd") == source
    stale = ref.read_bytes()
    run_refine_pipeline(scene, workspace)
    ref.write_bytes(stale)
    assert qa_reference(workspace, model) == source


def test_panel_qa_min_visual_score_option():
    assert qa_config(Options(), "auto/x").min_visual_score == 7.5
    assert qa_config(Options(use_visual_review=True, min_visual_score=7.0), "auto/x").min_visual_score == 7.0
    with pytest.raises(ValidationError):
        Options(min_visual_score=10.5)
    with pytest.raises(ValidationError):
        Options(min_visual_score=-0.5)


def test_flow_upload_and_refine(panel, workspace):
    create(panel)
    pack, layer = PROJECT + "/prompt-pack", PROJECT + "/layers/import"
    assert panel.post(pack).status_code == 400
    source = pose(workspace)
    upload(panel, source)
    run(panel, "plan")
    snapshot = lambda: panel.get(PROJECT + "/state").raise_for_status().json()
    initial = snapshot()
    part = next(p for p in initial["layers"] if p["crop_source"] != "full_body" and p["blend_mode"] == "normal")
    assert part["prompt_chroma"] and part["notes"] and part["ref_url"] is None
    assert panel.post(pack, json={"layer_ids": ["unknown"]}).status_code == 400
    assert panel.post(pack, json={"layer_ids": [[1]]}).status_code == 400
    subset = panel.post(pack, json={"layer_ids": [part["id"]]}).raise_for_status().json()
    assert [i["id"] for i in subset["items"]] == [part["id"]]
    full = panel.post(pack).raise_for_status().json()
    state = snapshot()
    assert len(full["items"]) == 59 and state["prompt_pack"]["zip_url"] == full["zip_url"]
    assert "?v=" in full["zip_url"] and panel.get(full["zip_url"]).content.startswith(b"PK")
    ref = state["prompt_pack"]["ref_urls"][part["ref_key"]]
    assert next(p for p in state["layers"] if p["id"] == part["id"])["ref_url"] == ref
    assert panel.get(ref).content.startswith(b"\x89PNG")
    pixels = Image.new("RGB", (64, 64), full["chroma_key_hex"])
    pixels.paste("red", (16, 16, 48, 48))
    buf = BytesIO()
    pixels.save(buf, "PNG")
    raw = buf.getvalue()
    data = "data:image/png;base64," + base64.b64encode(raw).decode()
    for bad in (dict(part_id="unknown"), dict(filename="unknown.png"), dict(filename=123),
                dict(part_id=part["id"], matte="bad"), dict(part_id=part["id"], placement="bad")):
        assert panel.post(layer, json=dict(bad, data=data)).status_code == 400
    a, b = next((a["id"], b["id"]) for a in state["layers"] for b in state["layers"]
                if a != b and len(a["id"]) == len(b["id"]))
    ambiguous = panel.post(layer, json=dict(filename=f"{a}-{b}.png", data=data))
    assert ambiguous.status_code == 400 and "Ambiguous" in ambiguous.json()["error"]
    assert panel.post(layer, json=dict(part_id=part["id"], base64="%%%")).status_code == 400
    report = workspace / "projects/studio/split_report.json"
    report.write_text('{"backend":"seethrough"}', encoding="utf8")
    result = panel.post(layer, json=dict(part_id=part["id"], data=data, placement="crop")).raise_for_status().json()
    assert result["matte_applied"] == "chroma" and result["placement"] == "crop"
    assert panel.get(result["thumbnail_url"]).status_code == 200
    with Image.open(BytesIO(panel.get(result["url"]).content)) as img, Image.open(source) as original:
        assert img.size == original.size and img.getchannel("A").getextrema() == (0, 255)
    assert snapshot()["split_report"]["backend"] == "manual" and len(snapshot()["layers"]) == 59
    run(panel, "refine")
    assert panel.get(PROJECT + "/files/model.psd").content.startswith(b"8BPS")
    for mime, params in [("image/png", dict(filename=a + ".png")),
                         ("application/octet-stream", dict(filename="任意.png", part_id=a))]:
        r = panel.post(layer, params=params, headers={"Content-Type": mime}, content=raw)
        assert r.raise_for_status().json()["part_id"] == a
    assert panel.post(layer, json=dict(base64=data.split(",")[1], filename=b + ".png")).json()["part_id"] == b


def test_flow_guards(workspace, monkeypatch):
    state = PanelState(workspace / "projects")
    with studio(workspace, None, state=state) as api:
        create(api)
        layer = PROJECT + "/layers/import"
        grid, sheet, unpack = (PROJECT + suffix for suffix in ("/grid-pack", "/grid/import", "/seethrough/unpack"))
        for route in ("/api/probe/planner", PROJECT + "/prompt-pack", layer, PROJECT + "/nine-view/import",
                      grid, sheet, unpack):
            request = api.build_request("POST", route)
            del request.headers["X-WT-Panel"]
            assert api.send(request).status_code == 403
            assert api.post(route, headers={"Origin": "https://example.invalid"}).status_code == 403
        state.active = object()
        assert api.post(PROJECT + "/nine-view/import", json={"base64": "eA=="}).status_code == 409
        assert api.post(grid).status_code == 409
        assert api.post(sheet, json={"base64": "eA=="}).status_code == 409
        assert api.post(unpack, content=b"8BPS").status_code == 409
        assert api.post(PROJECT + "/prompt-pack").status_code == 409
        assert api.post(layer, content=b"x", headers={"Content-Type": "image/png"}).status_code == 409
        state.active = None
        monkeypatch.setattr("wt_live2d.panel.server.MB", 1)
        assert api.post(unpack, content=b"8BPS" + bytes(253)).status_code == 413
        for mime, limit in (("image/png", 32), ("application/json", 44)):
            assert api.post(sheet, headers={"Content-Type": mime}, content=bytes(limit + 1)).status_code == 413
            assert api.post(layer, headers={"Content-Type": mime}, content=b"x" * (limit + 1)).status_code == 413


@pytest.mark.parametrize("original,expected", [(ValueError, RuntimeError), (PSD2LiveError, PSD2LiveError)])
def test_planner_redacted_error_type(original, expected):
    secret = uuid4().hex

    class Broken:
        def request(self):
            raise original("failure " + secret)

    client = SessionClient(Broken(), PanelRuntimeConfig(planner_api_key=secret), lambda *_: None)
    with pytest.raises(expected) as error:
        client.request()
    assert type(error.value) is expected and str(error.value) == "failure [已隐藏]"


@pytest.mark.parametrize("kind", ["is_symlink", "is_junction"])
def test_flow_rejects_links(workspace, monkeypatch, kind):
    state = PanelState(workspace / "projects")
    root = state.project("studio", True)
    target = root / "layers"
    target.mkdir()
    original = getattr(Path, kind)
    monkeypatch.setattr(Path, kind, lambda path: path == target or original(path))
    with pytest.raises(ValueError, match="含链接"):
        state.import_layer(root, b"invalid")
    with pytest.raises(ValueError, match="含链接"):
        state.import_nine_view(root, b"invalid")
    with pytest.raises(ValueError, match="含链接"):
        state.export_pack(root)


def test_probe_adapter_options(workspace, monkeypatch):
    events = []

    class Adapter:
        def __init__(self, url, key, **options):
            events.append((url, key, options))

        def list_models(self):
            return ["local-model"]

        def close(self):
            events.append("closed")

    monkeypatch.setattr("wt_live2d.panel.jobs.OpenAICompatPlannerAdapter", Adapter)
    state = PanelState(workspace)
    state.configure(dict(planner_backend="openai_compat", planner_api_key=uuid4().hex))
    assert state.probe_planner({"clear_planner_key": True})["models"] == ["local-model"]
    assert events == [("http://127.0.0.1:3425/v1", None, dict(max_retries=0, timeout_seconds=5.0)), "closed"]
    assert state.config.public()["planner_api_key_set"]


def test_settings_restart(workspace):
    state = PanelState(workspace)
    secrets = {key: uuid4().hex for key in ("image_api_key", "planner_api_key", "gemini_api_key", "psd2live_token")}
    prefs = dict(planner_backend="openai_compat", planner_base_url="https://example.invalid/v1",
                 image_backend="gemini_rest", image_base_url="https://images.invalid/v1",
                 image_model="custom-image", image_cooldown_seconds=17.5,
                 planner_model="custom", gemini_vertexai=True, psd2live_endpoint="http://localhost:9999/mcp")
    public = state.configure(prefs | secrets)
    with pytest.raises(ValueError):
        state.configure(dict(planner_model=public["planner_api_key_prefix"]))
    path = workspace / ".studio_settings.json"
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
    assert json.loads(raw) == PanelRuntimeConfig(**prefs).model_dump()
    assert all(secret[:6].encode() not in raw for secret in secrets.values())
    assert state.projects() == []
    assert PanelState(workspace).config == PanelRuntimeConfig(**prefs)
    path.write_bytes(json.dumps(prefs | secrets | {"extra": 1}).encode())
    assert PanelState(workspace).config == PanelRuntimeConfig(**prefs)
    path.write_bytes(b"{")
    assert PanelState(workspace).config == PanelRuntimeConfig()


def test_panel_env(workspace, monkeypatch):
    for key, value in dict(WT_PLANNER_BACKEND="openai_compat", WT_PLANNER_BASE_URL="http://localhost:3333/v1",
                           WT_PLANNER_MODEL="model", GEMINI_VERTEXAI="YES", GEMINI_PLANNER_MODEL="planner",
                           GEMINI_IMAGE_MODEL="image", PSD2LIVE_MCP_ENDPOINT="http://localhost:9999/mcp",
                           WT_PLANNER_API_KEY="gateway-key", GEMINI_API_KEY="gem-key", PSD2LIVE_MCP_TOKEN="mcp-token").items():
        monkeypatch.setenv(key, value)
    assert PanelState(workspace, load_env=False).config == PanelRuntimeConfig()
    cfg = PanelState(workspace).config
    assert cfg == PanelRuntimeConfig(planner_backend="openai_compat", planner_base_url="http://localhost:3333/v1",
                                     planner_model="model", gemini_vertexai=True, gemini_planner_model="planner",
                                     gemini_image_model="image", psd2live_endpoint="http://localhost:9999/mcp",
                                     planner_api_key="gateway-key", gemini_api_key="gem-key", psd2live_token="mcp-token")
    (workspace / ".studio_settings.json").write_bytes(
        b'{"planner_model":"saved","gemini_api_key":"fake","planner_backend":"bad","clear_planner_key":true}')
    monkeypatch.setenv("PSD2LIVE_MCP_ENDPOINT", "bad")
    assert PanelState(workspace).config == cfg.model_copy(update=dict(
        planner_model="saved", psd2live_endpoint=PanelRuntimeConfig().psd2live_endpoint))


@pytest.mark.parametrize("kind", ["is_symlink", "is_junction"])
def test_settings_links(workspace, monkeypatch, kind):
    path = workspace / ".studio_settings.json"
    path.write_bytes(b'{"planner_model":"unsafe"}')
    original = getattr(Path, kind)
    monkeypatch.setattr(Path, kind, lambda p: p == path or original(p))
    state = PanelState(workspace)
    assert state.config == PanelRuntimeConfig()
    with pytest.raises(PermissionError):
        state.configure(dict(planner_model="changed"))
    assert state.config == PanelRuntimeConfig() and path.read_bytes() == b'{"planner_model":"unsafe"}'


def test_panel_nine_import(panel, workspace):
    from zlib import crc32

    create(panel)
    upload(panel, pose(workspace))
    run(panel, "plan")
    route = PROJECT + "/nine-view/import"
    prompts = panel.get(PROJECT + "/state").json()["nine_view_prompts"]
    assert len(prompts) == 8 and all(i["status"] == "pending" and not i["ref_url"] for i in prompts)
    assert len(panel.post(PROJECT + "/prompt-pack").json()["nine_view"]["items"]) == 8
    buf = BytesIO()
    Image.new("RGB", (96, 96), "blue").save(buf, "PNG")
    raw = buf.getvalue()
    encoded = base64.b64encode(raw).decode()
    for bad in (dict(view="bad"), dict(view=[]), dict(filename=42), dict(filename="l_r.png")):
        assert panel.post(route, json=dict(bad, base64=encoded)).status_code == 400
    headers = {"Content-Type": "image/png"}
    big = bytearray(raw)
    big[16:24] = (8001).to_bytes(4, "big") + (8000).to_bytes(4, "big")
    big[29:33] = crc32(big[12:29]).to_bytes(4, "big")
    assert panel.post(route + "?view=l", content=bytes(big), headers=headers).status_code == 413
    one = panel.post(route + "?filename=nine_l.png", content=raw, headers=headers).raise_for_status().json()
    assert one["completed_views"] == ["c", "l"] and not one["complete"]
    assert Image.open(BytesIO(panel.get(one["sheet_url"]).content)).size == (1536, 1536)
    item = panel.get(PROJECT + "/state").json()["nine_view_prompts"][0]
    assert item["status"] == "ready" and item["url"] == one["saved_url"] and item["ref_url"]
    sheet = panel.post(route, json=dict(view="sheet", base64=encoded)).raise_for_status().json()
    assert sheet["complete"] and sheet["sheet_url"] == sheet["saved_url"]
    assert Image.open(BytesIO(panel.get(sheet["sheet_url"]).content)).size == (96, 96)


def test_grid_pixel_limit(panel, workspace):
    from zlib import crc32

    create(panel)
    upload(panel, pose(workspace))
    run(panel, "plan")
    big = bytearray(sprite())
    big[16:24] = (8001).to_bytes(4, "big") + (8000).to_bytes(4, "big")
    big[29:33] = crc32(big[12:29]).to_bytes(4, "big")
    headers = {"Content-Type": "image/png"}
    pack = panel.post(PROJECT + "/grid-pack", json={"layer_ids": ["009_brow_l"]}).raise_for_status().json()
    assert panel.post(PROJECT + "/grid/import", params={"sheet_id": pack["sheets"][0]["sheet_id"]},
                      content=bytes(big), headers=headers).status_code == 413


def test_seethrough_settings(workspace, monkeypatch):
    prefs = dict(seethrough_python="local env/python.exe", seethrough_repo="local repo")
    for key in prefs:
        monkeypatch.setenv(key.upper(), "env/" + key)
        assert getattr(PanelState(workspace).config, key) == "env/" + key
    with studio(workspace, None, state=PanelState(workspace)) as api:
        for key in prefs:
            for char in ("\x00", "\n", "\x1f"):
                assert api.post("/api/config", json={key: "a" + char + "b"}).status_code == 400
        api.post("/api/config", json=prefs).raise_for_status()
    assert PanelState(workspace).config == PanelRuntimeConfig(**prefs)
    PanelState(workspace).configure(dict.fromkeys(prefs, ""))
    assert PanelState(workspace).config == PanelRuntimeConfig()


def test_panel_grid_hybrid(panel, workspace, scene):
    from wt_live2d.orchestrator.pipeline import run_refine_pipeline

    create(panel)
    unpack, grid, sheet = (PROJECT + suffix for suffix in ("/seethrough/unpack", "/grid-pack", "/grid/import"))
    assert panel.post(unpack, content=b"8BPS").status_code == 400
    assert panel.post(grid).status_code == 400
    run_refine_pipeline(scene, workspace)
    raw = (workspace / "model.psd").read_bytes()
    source = workspace / "large.png"
    Image.new("RGB", (100, 40)).save(source)
    upload(panel, source)
    for invalid in (b"invalid", b"8BPS", raw):
        assert panel.post(unpack, content=invalid).status_code == 400
    with Image.open(workspace / "ref.png") as ref:
        ref.resize((224, 192)).save(source)
    upload(panel, source)
    report = panel.post(unpack, content=raw).raise_for_status().json()
    root = workspace / "projects/studio"
    assert not list(root.glob(".wt-*"))
    state = panel.get(PROJECT + "/state").json()
    assert state["manifest"]["canvas_width"] == 224 and state["manifest"]["canvas_height"] == 192
    assert len(state["layers"]) == report["layer_count"] > 0
    assert state["seethrough_base"] == dict(layer_count=report["layer_count"], hybrid=False)
    assert panel.post(grid).status_code == 400
    run(panel, "plan")
    panel.post(PROJECT + "/prompt-pack").raise_for_status()
    state = panel.get(PROJECT + "/state").json()
    assert len(state["layers"]) == 59 and all(p["prompt_chroma"] and p["ref_url"] for p in state["layers"])
    for bad in ({"unknown": 1}, {"preset": []}, {"layer_ids": [[]]}):
        assert panel.post(grid, json=bad).status_code == 400
    pack = panel.post(grid).raise_for_status().json()
    assert pack["preset"] == "core_face" and pack["nine_view_sheet_prompt"]["prompt"]
    assert panel.get(pack["zip_url"]).content.startswith(b"PK")
    sheets = panel.get(PROJECT + "/state").json()["grid_pack"]["sheets"]
    assert len(sheets) > 1
    for i, item in enumerate(sheets):
        assert item["ready_count"] == 0 and item["total_cells"] == len(item["cells"])
        assert item["ref_url"] == pack["ref_urls"][item["ref_key"]]
        assert panel.get(item["ref_url"]).content.startswith(b"\x89PNG")
        png = sprite(item["rows"], item["cols"])
        if i == 0:
            data = dict(base64=base64.b64encode(png).decode(), sheet_id=item["sheet_id"])
            for key in ("sheet_id", "filename", "matte", "preset"):
                assert panel.post(sheet, json=data | {key: []}).status_code == 400
            response = panel.post(sheet, json=data)
        else:
            response = panel.post(sheet, params={"filename": item["expected_filename"]},
                                  headers={"Content-Type": "image/png"}, content=png)
        assert response.raise_for_status().json()["hybrid_merged"]
    state = panel.get(PROJECT + "/state").json()
    assert state["seethrough_base"]["hybrid"] and state["split_report"]["backend"] == "hybrid"
    assert all(s["ready_count"] == s["total_cells"] for s in state["grid_pack"]["sheets"])
    assert len(state["layers"]) == 59 and state["layers"][0]["prompt_chroma"]
    assert any("seethrough_layers/" in p["image_path"] for p in state["manifest"]["layers"])
    run(panel, "refine")
    assert PSDImage.open(root / "model.psd").size == (224, 192)


def test_panel_grid_and_local_split(panel, workspace, scene, monkeypatch):
    from wt_live2d.orchestrator.pipeline import run_refine_pipeline
    from wt_live2d.splitters import seethrough_adapter

    create(panel)
    upload(panel, workspace / "ref.png")
    run_refine_pipeline(scene, workspace)
    calls = []

    def local(source, plan, root, **kwargs):
        calls.append(kwargs)
        return seethrough_adapter.unpack_seethrough_psd(workspace / "model.psd", source, root, plan)

    monkeypatch.setattr(seethrough_adapter, "run_seethrough_split", local)
    panel.post("/api/config", json=dict(seethrough_python="py", seethrough_repo="repo")).raise_for_status()
    run(panel, "split", backend="seethrough")
    assert calls == [dict(python_exe="py", repo_dir="repo")]
    run(panel, "split", backend="nb3-grid", grid_preset="essential", layer_ids=["009_brow_l"], force=True)
    state = panel.get(PROJECT + "/state").json()
    assert state["grid_pack"]["preset"] == "essential"
    assert state["seethrough_base"]["hybrid"]
    assert [p["id"] for p in state["layers"] if p["status"] == "ready"] == ["009_brow_l"]
    run(panel, "split", backend="nb3", layer_ids=["009_brow_l"])
    redrawn = panel.get(PROJECT + "/state").json()
    assert redrawn["seethrough_base"]["hybrid"]
    assert any("seethrough_layers/" in p["image_path"] for p in redrawn["manifest"]["layers"])


def test_image_env(workspace, monkeypatch):
    secret = uuid4().hex
    for name, value in dict(BACKEND="gemini_rest", BASE_URL="http://localhost:9010/v1/",
                            API_KEY=secret, MODEL="custom", COOLDOWN_SECONDS="22.5").items():
        monkeypatch.setenv("WT_IMAGE_" + name, value)
    assert PanelState(workspace, load_env=False).config == PanelRuntimeConfig()
    assert PanelState(workspace).config == PanelRuntimeConfig(
        image_backend="gemini_rest", image_base_url="http://localhost:9010/v1", image_api_key=secret,
        image_model="custom", image_cooldown_seconds=22.5)
    for invalid in ("bad", "nan", "inf", "-1", "301"):
        monkeypatch.setenv("WT_IMAGE_COOLDOWN_SECONDS", invalid)
        assert PanelState(workspace).config.image_cooldown_seconds == 15


def test_image_config_and_probe(workspace):
    saved, transient = uuid4().hex, uuid4().hex
    closed = []

    class Gateway:
        def __init__(self, cfg):
            self.cfg = cfg

        def list_models(self):
            if self.cfg.image_api_key == transient:
                raise RuntimeError(f"denied {saved} {transient}")
            return [saved] + [str(i) for i in range(300)]

        def close(self):
            closed.append(self.cfg.image_api_key)

    state = PanelState(workspace, image_factory=Gateway)
    with studio(workspace, None, state=state) as api:
        route = "/api/probe/image"
        assert api.post(route).json() == dict(backend="gemini", vertexai=False, ok=False,
                                             models=["gemini-nano-banana-3"], count=1, error="未配置 Gemini API 密钥")
        cfg = api.post("/api/config", json=dict(image_api_key=" " + saved + " ", gemini_api_key=uuid4().hex,
                                                gemini_vertexai=True, gemini_image_model="official")).raise_for_status()
        assert cfg.json()["image_api_key_prefix"] == saved[:6] + "..." and saved not in cfg.text
        assert api.post(route).json() == dict(backend="gemini", vertexai=True, ok=True,
                                             models=["official"], count=1, error=None)
        for bad in (dict(image_model=saved), dict(planner_model=saved[:6] + "..."), dict(clear_image_key=1),
                    dict(image_base_url="http://remote.invalid/v1"), dict(image_cooldown_seconds=301)):
            assert api.post("/api/config", json=bad).status_code == 400
        for bad in (dict(image_model="x"), dict(gemini_api_key=saved), dict(image_base_url="http://remote.invalid")):
            assert api.post(route, json=bad).status_code == 400
        overrides = dict(image_backend="gemini_rest", image_base_url="https://images.invalid/v1/")
        result = api.post(route, json=dict(overrides, image_api_key=" ")).raise_for_status().json()
        assert result["ok"] and result["count"] == 301 and len(result["models"]) == 300
        assert result["base_url"] == "https://images.invalid/v1" and result["models"][0] == "[已隐藏]"
        failed = api.post(route, json=dict(overrides, image_api_key=transient)).raise_for_status().json()
        assert not failed["ok"] and failed["models"] == [] and failed["count"] == 0
        assert failed["error"] == "denied [已隐藏] [已隐藏]"
        assert api.post(route, json=dict(overrides, clear_image_key=True)).json()["ok"]
        assert closed == [saved, transient, None]
        assert state.config.image_backend == "gemini" and state.config.image_api_key == saved
        assert not api.post("/api/config", json=dict(clear_image_key=True)).json()["image_api_key_set"]


@pytest.mark.parametrize("backend,adapter", [("openai_images", "OpenAICompatImageAdapter"),
                                             ("gemini_rest", "GeminiRestImageAdapter")])
def test_image_gateway_jobs(workspace, monkeypatch, backend, adapter):
    from wt_live2d.panel import jobs

    key = uuid4().hex
    requests, options, closed, delays = [], [], [], []
    source = pose(workspace)
    data = base64.b64encode(source.read_bytes()).decode()

    def respond(request):
        assert request.headers["authorization"] == "Bearer " + key
        requests.append(request.url.path)
        if request.method == "GET":
            assert request.url.path == "/v1/models"
            return httpx.Response(200, json={"data": [{"id": "studio-model"}]})
        if backend == "openai_images":
            assert request.url.path == "/v1/images/edits" and b"studio-model" in request.content
            return httpx.Response(200, json={"data": [{"b64_json": data}]})
        assert request.url.path == "/v1beta/models/studio-model:generateContent"
        part = {"inlineData": {"mimeType": "image/png", "data": data}}
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [part]}}]})

    class Gateway(getattr(jobs, adapter)):
        def __init__(self, url, token, **kwargs):
            options.append(kwargs)
            transport = httpx.MockTransport(respond)
            super().__init__(url, token, http_client=httpx.Client(transport=transport),
                             clock=lambda: 0, sleeper=delays.append, **kwargs)

        def close(self):
            self.client.close()
            closed.append(True)

    monkeypatch.setattr(jobs, adapter, Gateway)
    state = PanelState(workspace / "projects")
    with studio(workspace, None, state=state) as api:
        prefs = dict(image_backend=backend, image_model="studio-model", image_cooldown_seconds=19,
                     image_base_url="http://localhost:8100/v1", image_api_key=key)
        public = api.post("/api/config", json=prefs).raise_for_status().json()
        assert public["image_api_key_set"] and not public["gemini_api_key_set"]
        raw = (state.root / ".studio_settings.json").read_text(encoding="utf-8")
        assert key[:6] not in raw and "image_api_key" not in raw and json.loads(raw)["image_cooldown_seconds"] == 19
        assert api.post("/api/probe/image").raise_for_status().json() == dict(
            backend=backend, base_url=prefs["image_base_url"], ok=True, count=1, models=["studio-model"], error=None)
        create(api)
        upload(api, source)
        run(api, "split", backend="nb3-grid", layer_ids=["009_brow_l"])
        assert len(requests) == 2
        run(api, "run")
        assert len(requests) > 2 and len(closed) == 3
        assert options == [dict(min_interval_seconds=0, timeout_seconds=5.0)] + [dict(min_interval_seconds=19)] * 2
        assert delays and set(delays) == {19}


def test_image_gateway_with_google_planning_and_review(workspace, service):
    images = OfflineClient()
    reviewer = Reviewer(9)
    closed = []

    class Google:
        def plan_json(self, model, prompt, png, schema):
            assert model == "google-planner"
            if schema.__name__ == "SplitPlan":
                return plan
            return reviewer.plan_json(model, prompt, png, schema)

        def close(self):
            closed.append("google")

    images.close = lambda: closed.append("image")
    state = PanelState(workspace / "projects", gemini_factory=lambda cfg: Google(), image_factory=lambda cfg: images)
    with studio(workspace, None, state=state) as api:
        create(api)
        source = pose(workspace)
        service.png = source.read_bytes()
        upload(api, source)
        run(api, "plan")
        plan = api.get(PROJECT + "/state").json()["plan"]
        plan["layers_front_to_back"] = plan["layers_front_to_back"][:2]
        prefs = dict(image_backend="gemini_rest", image_model="rest-image", gemini_planner_model="google-planner",
                     psd2live_endpoint=service.url, psd2live_token=service.token)
        api.post("/api/config", json=prefs).raise_for_status()
        run(api, "run", mode="dynamic", rig=True, qa=True, use_visual_review=True)
        assert [call[0] for call in images.calls] == ["rest-image"] * 2
        assert len(reviewer.requests) == 1 and sorted(closed) == ["google", "google", "image"]


def test_structure_gate_summary(panel):
    script = panel.get("/static/app.js").text
    summary = script.split("function reports() {", 1)[1].split("pre_rig_cyan.png", 1)[0]
    assert "innerHTML" not in script
    assert "const checks = audit?.structure_checks" in summary
    assert "checks?.semi_ring_leak_pixels > 0" in summary
    assert "' · 半透环漏色 ' + checks.semi_ring_leak_pixels + 'px'" in summary
    assert "checks?.semi_ring_leak_pixels === 0 && audit?.scale > 0" in summary
    assert "' · 半透环 0'" in summary
    assert "checks?.fragmented_layers?.length > 0" in summary
    assert "' · 碎裂图层 ' + checks.fragmented_layers.length + ' 个 (max ' + checks.max_layer_components" in summary
    assert "checks?.fragmented_layers?.length === 0 && audit?.scale > 0" in summary
    assert "' · 碎裂 0'" in summary


def test_package_vts_http(panel, workspace):
    from test_moc3_and_vts_packager import binary

    create(panel)
    endpoint = PROJECT + "/package-vts"
    request = panel.build_request("POST", endpoint, json={})
    del request.headers["X-WT-Panel"]
    assert panel.send(request).status_code == 403
    assert panel.post(endpoint, headers={"Origin": "https://example.invalid"}, json={}).status_code == 403
    assert panel.post(endpoint, json={}).status_code == 400
    root = workspace / "projects/studio"
    folder = root / "exports/moc3"
    folder.mkdir(parents=True)
    (folder / "model.moc3").write_bytes(binary())
    (folder / "model.model3.json").write_text(json.dumps({
        "FileReferences": {"Moc": "model.moc3", "Textures": ["texture.png"]}
    }), encoding="utf8")
    image = Image.new("RGBA", (64, 64))
    image.paste("red", (16, 16, 48, 48))
    image.save(folder / "texture.png")
    image.save(root / "source.png")
    (root / "rig_report.json").write_text('{"regions":{"face":[0,0,100,100]}}', encoding="utf8")
    for bad in ({"out": "bad"}, {"mode": "bad"}, {"model_name": ""}, {"model_name": "../bad"},
                {"model_name": 123}, {"pack_zip": 1}):
        response = panel.post(endpoint, json=bad)
        assert response.status_code == 400 and "error" in response.json()
    for mode in ("face", "mouse", "face"):
        response = panel.post(endpoint, json={"mode": mode, "model_name": "Demo"})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["mode"] == mode and result["zip_crc_ok"]
        assert panel.get(result["zip_url"]).content.startswith(b"PK")
        assert panel.get(result["icon_url"]).status_code == 200
        assert panel.get(result["vtube_url"]).json() == panel.get(result["preset_urls"][mode]).json()
        snapshot = panel.get(PROJECT + "/state").json()
        assert snapshot["vts_package"] == result
        info = snapshot["moc3_info"]
        assert info["counts"]["parameters"] == 2 and info["texture_bleed"]["rim_pixels"] > 0
        assert "model_dir" not in result and "zip_path" not in result
        assert str(workspace) not in str([info, result]).replace(chr(92)*2, chr(92))
    assert panel.post(endpoint, json={"pack_zip": False}).json()["zip_url"] is None
