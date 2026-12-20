import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from threading import Thread
from unittest.mock import Mock
from uuid import uuid4, UUID

from PIL import Image
import pytest

from wt_live2d import cli
from wt_live2d.rigging import psd2live_mcp
from wt_live2d.rigging.psd2live_mcp import (
    decode_java_prefs, discover_local_psd2live_mcp,
    PSD2LiveConfigError, PSD2LiveError, PSD2LiveGeometryError,
    PSD2LiveMCPClient, PSD2LiveOperationError,
)
from wt_live2d.schema.rig import EditStep


def test_java_prefs():
    assert decode_java_prefs("") == ""
    assert decode_java_prefs("Ab/c/D//9/u4e2D") == "AbCD/9中"


def test_discovery(workspace):
    path = workspace / "mcp-runtime.json"
    prefs = {"agent_mcp_bearer_token": "  abc/d//e  ", "agent_mcp_port": "1024"}

    def discover():
        return discover_local_psd2live_mcp(runtime_path=path, reg_reader=prefs.get)

    assert discover() == ("http://127.0.0.1:1024/mcp", "abcD/e")
    for host in ("localhost", "127.0.0.1", "[::1]"):
        url = f"http://{host}:12345/mcp"
        path.write_text(json.dumps({"endpoint": url}), encoding="utf-8")
        assert discover() == (url, "abcD/e")
    path.write_bytes(b"{")
    prefs["agent_mcp_port"] = "65535"
    assert discover()[0] == "http://127.0.0.1:65535/mcp"
    prefs["agent_mcp_bearer_token"] = " "
    for port in ("1023", "65536", "12ab", None):
        prefs["agent_mcp_port"] = port
        assert discover() == (None, None)
    path.write_bytes(b"[]")
    assert discover_local_psd2live_mcp(runtime_path=path, reg_reader={}.get) == (None, None)


@pytest.mark.parametrize("method", ["is_symlink", "is_junction"])
@pytest.mark.parametrize("parent", [False, True])
def test_discovery_rejects_links(workspace, monkeypatch, method, parent):
    path = workspace / "runtime.json"
    path.write_bytes(b'{"endpoint":"http://localhost:4321/mcp"}')
    linked = path.parent if parent else path
    monkeypatch.setattr(Path, method, lambda p: p == linked)
    assert discover_local_psd2live_mcp(runtime_path=path, reg_reader={}.get) == (None, None)


@pytest.mark.parametrize("url", [
    "http://example.org:1234/mcp", "http://user@localhost:1234", "https://localhost:1234",
    "http://localhost:0", "http://localhost:65536", "http://localhost",
    "http://[::1]suffix:1234", "http://[::1", "http://example.org\\@localhost:1234",
])
def test_untrusted_endpoint(workspace, monkeypatch, url):
    path = workspace / "runtime.json"
    path.write_text(json.dumps({"endpoint": url}), encoding="utf-8")
    assert discover_local_psd2live_mcp(runtime_path=path, reg_reader={}.get) == (None, None)
    monkeypatch.delenv("PSD2LIVE_MCP_TOKEN", raising=False)
    monkeypatch.setattr(psd2live_mcp, "discover_local_psd2live_mcp", lambda: (None, "local-secret"))
    with pytest.raises(PSD2LiveConfigError):
        PSD2LiveMCPClient(endpoint=url)


def test_client_checks_final_endpoint(monkeypatch):
    monkeypatch.delenv("PSD2LIVE_MCP_ENDPOINT", raising=False)
    monkeypatch.delenv("PSD2LIVE_MCP_TOKEN", raising=False)
    monkeypatch.setattr(psd2live_mcp, "discover_local_psd2live_mcp",
                        lambda: ("http://example.org:1234/mcp", uuid4().hex))
    with pytest.raises(PSD2LiveConfigError):
        PSD2LiveMCPClient()


def test_run_rig_discovery(workspace, monkeypatch, capsys):
    pipeline = Mock(return_value=Mock(mae_before=0.2, mae_after=0.1))
    monkeypatch.setattr(cli, "run_end_to_end_pipeline", pipeline)
    monkeypatch.setenv("PSD2LIVE_MCP_TOKEN", "  ")
    args = ["run", "--image", "unused", "--out", str(workspace), "--rig"]
    assert cli.main(args) == 1
    assert "PSD2LIVE_MCP_TOKEN is required" in capsys.readouterr().err
    pipeline.assert_not_called()
    monkeypatch.setattr(psd2live_mcp, "discover_local_psd2live_mcp", lambda: (None, uuid4().hex))
    assert cli.main(args) == 0
    pipeline.assert_called_once()
    assert pipeline.call_args.kwargs["rig"] is True


def test_client_discovery(service, monkeypatch):
    monkeypatch.delenv("PSD2LIVE_MCP_ENDPOINT")
    monkeypatch.setenv("PSD2LIVE_MCP_TOKEN", " ")
    calls = []

    def discover():
        calls.append(True)
        return service.url, service.token

    monkeypatch.setattr(psd2live_mcp, "discover_local_psd2live_mcp", discover)
    with PSD2LiveMCPClient() as client:
        assert client.endpoint == service.url
        assert client.initialize() == service.mode
    monkeypatch.setenv("PSD2LIVE_MCP_TOKEN", service.token)
    monkeypatch.setenv("PSD2LIVE_MCP_ENDPOINT", service.url)
    with pytest.raises(PSD2LiveConfigError):
        PSD2LiveMCPClient(token="")
    with PSD2LiveMCPClient() as client:
        assert client.initialize() == service.mode
    assert len(calls) == 1


class Service:
    mode = "core"
    state = "opaque:0"
    failure = None
    violations = False
    preview_response = None
    status = "completed"
    polls = 0
    generated = False
    reject_checkout = False
    rename_export = False
    pose_sheet = False

    def __init__(self):
        self.token = uuid4().hex
        self.methods = []
        self.calls = []
        self.routes = []
        self.ids = set()
        self.session = uuid4().hex
        buf = BytesIO()
        Image.new("RGBA", (64, 96), "blue").save(buf, format="PNG")
        self.png = buf.getvalue()
        self.tile_colors = [(40 + 20 * i, 255 - 20 * i, 60 + 10 * i, 255) for i in range(9)]
        sheet = Image.new("RGBA", (192, 312), (32, 35, 42, 255))
        for index, color in enumerate(self.tile_colors):
            sheet.paste(Image.new("RGBA", (64, 96), color),
                        ((index % 3) * 64, (index // 3) * 104 + 8))
        buf = BytesIO()
        sheet.save(buf, format="PNG")
        self.sheet_png = buf.getvalue()

    def client(self, **kwargs):
        return PSD2LiveMCPClient(self.url, self.token, **kwargs)

    def execute(self, op, req):
        self.calls.append((op, req))

        def stale():
            return {"error": {"code": "state_conflict", "message": "stale",
                              "expected_state": req.get("state"), "actual_state": self.state}}

        if op == self.failure or (op == "history_checkout" and self.reject_checkout):
            return {"error": {"code": "blocked", "message": f"failed {op}"}}
        if op == "workspace_inspect":
            if req.get("scope") == "generation":
                return {"scope": "generation", "project_id": "p1", "state": self.state,
                        "generated": self.generated, "pending_layers": []}
            return {"scope": "project", "project_id": "p1", "state": self.state,
                    "canvas": [64, 96], "quality": {"overrides": [], "skeleton": []}}
        if op == "workspace_overview":
            return {"project_id": "p1", "state": self.state, "quality": {"score": 93},
                    "layers": {"total": 3, "items": [
                        {"id": "layer_a", "name": "a"}, {"id": "layer_b", "name": "b"},
                        {"id": "wtref_0_0", "name": "nine_view_sheet"},
                    ]}}
        if op == "workspace_preview_edits":
            if req.get("project_id") != "p1" or req.get("state") != self.state:
                return stale()
            rid = req.get("request_id")
            if not rid or UUID(rid).version != 4:
                return {"error": {"code": "bad_id", "message": "invalid request_id"}}
            if self.preview_response is not None:
                return self.preview_response
            return {"dry_run": True, "would_change": True, "would_commit": not self.violations,
                    "changed": ["mesh:1"], "diagnostics": {
                        "violations": [{"reason": "fold"}] if self.violations else [],
                        "warnings": [{"reason": "stretch"}],
                    }}
        if op == "test_async":
            return {"id": "job-42", "terminal": False}
        if op == "job_wait":
            self.polls += 1
            if self.polls == 1:
                return {"id": "job-42", "terminal": False}
            return {"id": "job-42", "terminal": True, "status": self.status,
                    "result": {"state": "async-state", "count": 4}}
        if op == "view_render_poses":
            if "state" in req or "project_id" in req or "request_id" in req:
                return {"error": {"code": "invalid_request", "message": "unknown field in view request"}}
            viewport = {"mode": "canvas_rect", "left": 0, "top": 0, "width": 64, "height": 96}
            poses = req.get("poses")
            if (req.get("viewport") != viewport
                    or not isinstance(poses, list) or not poses
                    or not all(isinstance(p, dict) and all(isinstance(v, (int, float)) for v in p.values())
                               for p in poses)):
                return {"error": {"code": "invalid_request", "message": "invalid viewport or poses"}}
            if self.pose_sheet:
                tiles = [{"id": f"pose_{i + 1}", "viewId": f"view_{i + 1}",
                          "imageRect": [(i % 3) * 64, (i // 3) * 104 + 8, 64, 96],
                          "parameters": pose} for i, pose in enumerate(poses)]
                return {"physicsSimulated": True, "comparison": "poses", "width": 192,
                        "height": ((len(poses) + 2) // 3) * 104, "canvasRect": [0, 0, 64, 96],
                        "commonParameters": {}, "revisionId": "rev-1", "tiles": tiles}
            return {}
        if op in ("workspace_list_operations", "workspace_get_operation"):
            return {}
        if op == "project_import_psd":
            if not req.get("state") or "project_id" not in req:
                return {"error": {"code": "invalid_request", "message": "arguments.request: missing state"}}
            if req["state"] != self.state or req["project_id"] not in (None, "p1"):
                return stale()
        elif req.get("project_id") != "p1" or req.get("state") != self.state:
            return stale()
        rid = req.get("request_id")
        if not rid or rid in self.ids or UUID(rid).version != 4:
            return {"error": {"code": "bad_id", "message": "invalid request_id"}}
        self.ids.add(rid)
        self.state = uuid4().hex
        data = {"project_id": "p1", "state": self.state}
        if op == "history_checkpoint":
            if not req.get("summary"):
                return {"error": {"code": "invalid_request", "message": "arguments.request: missing summary"}}
            data["history_node_id"] = "node-7"
        elif op == "material_import":
            if not isinstance(req.get("paths"), list) or not req["paths"]:
                return {"error": {"code": "invalid_request", "message": "arguments.request: missing paths"}}
            data["changed"] = ["material:sheet"]
        elif op == "reference_place_grid":
            if not req.get("x_parameter") or not req.get("x_values") or not req.get("y_values"):
                return {"error": {"code": "invalid_request", "message": "arguments.request: missing x_parameter"}}
            data["changed"] = ["layer:refgrid_0_0"]
        elif op == "project_save_as":
            Path(req["path"]).write_text("mock project", encoding="utf-8")
        elif op == "project_export_target":
            if not req.get("output_directory"):
                return {"error": {"code": "invalid_request", "message": "arguments.request: missing output_directory"}}
            directory = Path(req["output_directory"])
            directory.mkdir(parents=True, exist_ok=True)
            stem = "renamed" if self.rename_export else "model"
            output = directory / f"{stem}.{req['target']}"
            target = req["target"]
            files = [output.name]
            if target in ("moc3", "cmo3"):
                output.write_bytes((b"MOC3" if target == "moc3" else b"CAFF") + bytes(60))
            else:
                output.write_bytes(target.encode())
            if target == "moc3":
                entry = directory / f"{stem}.model3.json"
                Image.new("RGBA", (4, 4), "red").save(directory / "texture.png")
                entry.write_text(json.dumps({"Version": 3, "FileReferences": {
                    "Moc": output.name, "Textures": ["texture.png"],
                }}), encoding="utf-8")
                files.extend([entry.name, "texture.png"])
            losses = [
                {"object": "mesh:1", "feature": "parameter_grid", "handling": "approximated", "note": "too many axes"},
                {"object": "mesh:2", "feature": "structure", "handling": "dropped", "note": "not representable"},
            ]
            (directory / f"{output.name}.report.json").write_text(json.dumps({
                "target": req["target"], "compiler": "3.13.2", "files": files, "losses": losses,
            }), encoding="utf-8")
            data.update(target=req["target"], compiler="3.13.2", directory=str(directory),
                        files=files, losses=losses)
        return data


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        svc = self.server.service
        if self.path != "/mcp":
            return self.send_error(404)
        if self.headers.get("Authorization") != f"Bearer {svc.token}":
            return self.send_error(401)
        if (self.headers.get("Accept") != "application/json, text/event-stream"
                or self.headers.get("Content-Type") != "application/json"):
            return self.send_error(406)
        rpc = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        method = rpc["method"]
        svc.methods.append(method)
        if method != "initialize" and self.headers.get("Mcp-Session-Id") != svc.session:
            return self.send_error(403)
        if method == "notifications/initialized" and "id" not in rpc:
            self.send_response(202)
            self.end_headers()
            return
        if method == "initialize":
            result = {"protocolVersion": rpc["params"]["protocolVersion"]}
        elif method == "tools/list":
            names = ["workspace_inspect", "workspace_overview", "workspace_apply_edits",
                     "workspace_preview_edits", "workspace_list_operations", "workspace_get_operation"]
            names += (["workspace_call", "project", "model", "view", "job", "reference",
                       "history", "material"] if svc.mode == "core"
                      else ["project_import_psd", "rig_generate", "job_wait", "test_async"])
            result = {"tools": [{"name": name} for name in names]}
        elif method == "tools/call":
            params = rpc["params"]
            name, args = params["name"], params["arguments"]
            svc.routes.append((name, args))
            if name == "workspace_call":
                op = args["operation"]
            elif "op" in args:
                op = name + "_" + args["op"]
            else:
                op = name
            data = svc.execute(op, args["request"])
            payload = {"operation": op, "ok": "error" not in data}
            if payload["ok"]:
                payload["data"] = data
            else:
                payload.update(data)
            result = {"content": []}
            if op in ("view_render_poses", "workspace_inspect"):
                if op == "view_render_poses" and payload["ok"]:
                    if "tiles" in payload.get("data", {}):
                        result["content"].append({"type": "image", "mimeType": "image/png",
                                                  "data": base64.b64encode(svc.sheet_png).decode()})
                    else:
                        result["content"].extend({"type": "image", "mimeType": "image/png",
                                                  "data": base64.b64encode(svc.png).decode()}
                                                 for _ in args["request"]["poses"])
                result["content"].append({"type": "text", "text": json.dumps(payload)})
            else:
                result["structuredContent"] = payload
        else:
            return self.send_error(400)
        body = json.dumps({"jsonrpc": "2.0", "id": rpc["id"], "result": result})
        sse = method == "tools/call"
        if sse:
            body = (': ping\n\ndata: {"method":"notifications/progress"}\n\n'
                    'event: message\ndata: ' + body + '\n\n')
        self.send_response(200)
        if method == "initialize":
            self.send_header("Mcp-Session-Id", svc.session)
        self.send_header("Content-Type", "text/event-stream" if sse else "application/json")
        self.end_headers()
        self.wfile.write(body.encode())


@pytest.fixture
def service(monkeypatch):
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        svc = server.service = Service()
        svc.url = f"http://127.0.0.1:{server.server_port}/mcp"
        monkeypatch.setenv("PSD2LIVE_MCP_ENDPOINT", svc.url)
        monkeypatch.setenv("PSD2LIVE_MCP_TOKEN", svc.token)
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield svc
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("mode", ["core", "full"])
def test_routing_and_session(service, mode):
    service.mode = mode
    with PSD2LiveMCPClient() as client:
        assert client.initialize() == mode
        client.inspect()
        assert client.project_id == "p1" and client.state == "opaque:0"
        client.call("project_import_psd", {"path": "demo.psd", "state": "opaque:0", "project_id": "p1"},
                    with_request_id=True, wait_ms=7)
        client.call("rig_generate", include_context=True, with_request_id=True, wait_ms=9)
        client.list_operations(domain="rig", query="generate")
        client.get_operation("rig_generate")
    assert service.methods[:3] == ["initialize", "notifications/initialized", "tools/list"]
    inspect, project, rig, listing, lookup = service.routes
    assert inspect == ("workspace_inspect", {"request": {"scope": "project"}})
    assert listing == ("workspace_list_operations", {"request": {"domain": "rig", "query": "generate"}})
    assert lookup == ("workspace_get_operation", {"request": {"id": "rig_generate"}})
    if mode == "core":
        assert project[0] == "project" and project[1]["op"] == "import_psd"
        assert project[1]["wait_ms"] == 7
        assert rig[0] == "workspace_call" and rig[1]["operation"] == "rig_generate"
        assert rig[1]["wait_ms"] == 9
    else:
        assert [project[0], rig[0]] == ["project_import_psd", "rig_generate"]
        assert set(project[1]) == set(rig[1]) == {"request"}


@pytest.mark.parametrize("mode", ["core", "full"])
def test_direct_edit_wait_ms(service, mode):
    service.mode = mode
    edits = [{"operation": "rig_deform", "request": {"x": 2}}]
    with service.client() as client:
        client.inspect()
        client.call("workspace_preview_edits", {"edits": edits}, include_context=True,
                    with_request_id=True, wait_ms=0)
        client.call("workspace_apply_edits", {"edits": edits, "summary": "batch"},
                    include_context=True, with_request_id=True, wait_ms=17)
    preview, apply = service.routes[-2:]
    assert [preview[0], apply[0]] == ["workspace_preview_edits", "workspace_apply_edits"]
    for (_, args), wait in [(preview, 0), (apply, 17)]:
        assert "wait_ms" not in args["request"]
        if mode == "core":
            assert args["wait_ms"] == wait
        else:
            assert "wait_ms" not in args


def test_auth(service):
    with pytest.raises(PSD2LiveConfigError):
        PSD2LiveMCPClient(token=" ")
    with PSD2LiveMCPClient(service.url, uuid4().hex) as client:
        with pytest.raises(PSD2LiveError, match="401"):
            client.initialize()


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
def test_job(service, status):
    service.status = status
    with service.client(job_poll_timeout_ms=27) as client:
        if status == "completed":
            result = client.call("test_async")
            assert result.data["count"] == 4 and client.state == "async-state"
        else:
            with pytest.raises(PSD2LiveOperationError, match=status):
                client.call("test_async")
            assert client.state is None
        assert service.calls[1:] == [("job_wait", {"id": "job-42", "timeout_ms": 27})] * 2


def test_job_timeout(service):
    with service.client(max_job_wait_seconds=0) as client:
        with pytest.raises(PSD2LiveOperationError, match="job_timeout"):
            client.call("test_async")
        assert service.polls == 0


def test_compare_and_swap(service):
    edits = [EditStep(operation="rig_deform", request={"x": n}) for n in (2, 5)]
    with service.client() as client:
        client.overview()
        service.violations = True
        with pytest.raises(PSD2LiveGeometryError) as exc:
            client.apply_edits(edits, "blocked")
        assert exc.value.diagnostics.violations == [{"reason": "fold"}]
        assert exc.value.diagnostics.would_change and not exc.value.diagnostics.would_commit
        assert exc.value.diagnostics.changed == ["mesh:1"]
        assert [op for op, _ in service.calls] == ["workspace_overview", "workspace_preview_edits"]
        service.violations = False
        diagnostics = client.preview_edits(edits)
        assert diagnostics.dry_run and diagnostics.would_change and diagnostics.would_commit
        assert diagnostics.changed == ["mesh:1"] and diagnostics.violations == []
        assert diagnostics.warnings == [{"reason": "stretch"}]
        client.apply_edits(edits, "batch")
        preview, apply = service.calls[-2:]
        assert preview[0] == "workspace_preview_edits" and apply[0] == "workspace_apply_edits"
        assert preview[1]["edits"] == apply[1]["edits"] == [e.model_dump() for e in edits]
        assert preview[1]["state"] == apply[1]["state"] == "opaque:0"
        assert client.state == service.state != "opaque:0"
        with pytest.raises(PSD2LiveOperationError) as exc:
            client.apply_edits(edits, "stale", state="old", preview_first=False)
        assert exc.value.code == "state_conflict"
        assert exc.value.expected_state == "old"
        assert exc.value.actual_state == client.state == service.state


def test_flat_preview_and_nested_precedence(service):
    edits = [EditStep(operation="rig_deform", request={})]
    with service.client() as client:
        client.inspect()
        service.preview_response = {"would_change": True, "violations": [{"reason": "fold"}]}
        flat = client.preview_edits(edits)
        assert flat.would_change and flat.violations == [{"reason": "fold"}]
        service.preview_response["diagnostics"] = {"violations": []}
        merged = client.preview_edits(edits)
        assert merged.would_change and merged.violations == []


@pytest.mark.parametrize("invalid", [None, [], "invalid"])
def test_malformed_preview_does_not_commit(service, invalid):
    service.preview_response = {"would_commit": True, "diagnostics": invalid}
    with service.client() as client:
        client.inspect()
        with pytest.raises(PSD2LiveError, match="diagnostics"):
            client.apply_edits([EditStep(operation="rig_deform", request={})], "invalid")
    assert "workspace_apply_edits" not in dict(service.calls)
