"""Synchronous Streamable HTTP transport and PSD2Live operation routing."""

import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from ..schema.rig import EditStep, PreviewDiagnostics, RigConfig, RigRunReport

def decode_java_prefs(value: str) -> str:
    def unescape(match):
        digits = match.group(1)
        return chr(int(digits, 16)) if digits else match[0][1].upper()

    return re.sub(r"/(?:u([0-9a-fA-F]{4})|.)", unescape, value, flags=re.DOTALL)


def is_local_mcp_endpoint(value: str) -> bool:
    # Match the entire authority to avoid ambiguous userinfo and bracket suffixes.
    if not isinstance(value, str) or re.search(r"[\s\\?#\x00-\x1f\x7f]", value):
        return False
    try:
        url = urlsplit(value)
        return (url.scheme == "http" and bool(url.port)
                and bool(re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\]):[0-9]+",
                                      url.netloc, re.ASCII | re.IGNORECASE)))
    except ValueError:
        return False


def _read_agent_pref(name):
    import winreg

    key = r"Software\JavaSoft\Prefs\io\github\psd2live\agent"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as agent:
        return winreg.QueryValueEx(agent, name)[0]


def discover_local_psd2live_mcp(*, runtime_path=None, reg_reader=None) -> tuple[str | None, str | None]:
    endpoint = None
    try:
        path = (Path(runtime_path) if runtime_path is not None
                else Path.home() / ".psd2live" / "mcp-runtime.json")
        if not any(p.is_symlink() or p.is_junction() for p in (path.parent, path)) and path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and is_local_mcp_endpoint(data.get("endpoint")):
                endpoint = data["endpoint"]
    except (OSError, ValueError, TypeError, RuntimeError):
        pass  # Missing or malformed runtime data still permits the port fallback.

    if reg_reader is None:
        if sys.platform != "win32":
            return endpoint, None
        reg_reader = _read_agent_pref

    def read(name):
        try:
            value = reg_reader(name)
            return decode_java_prefs(value).strip() if isinstance(value, str) else ""
        except (OSError, ValueError, KeyError, ImportError):
            return ""

    token = read("agent_mcp_bearer_token")
    if not endpoint:
        port = read("agent_mcp_port")
        if re.fullmatch(r"[0-9]{4,5}", port) and 1024 <= int(port) <= 65535:
            endpoint = f"http://127.0.0.1:{int(port)}/mcp"
    return endpoint, token or None


_DIRECT = {
    "workspace_overview", "workspace_inspect", "workspace_list_operations",
    "workspace_get_operation", "workspace_apply_edits", "workspace_preview_edits",
    "rig_deform", "keyform_apply", "author_axis", "author_physics", "author_compile",
}


class PSD2LiveError(RuntimeError):
    pass


class PSD2LiveConfigError(ValueError):
    pass


class PSD2LiveOperationError(PSD2LiveError):
    def __init__(self, code, message, details=None):
        self.code = code
        self.message = message
        self.details = details or {}
        self.expected_state = self.details.get("expected_state")
        self.actual_state = self.details.get("actual_state")
        super().__init__(f"{code}: {message}")


class PSD2LiveGeometryError(PSD2LiveOperationError):
    def __init__(self, diagnostics: PreviewDiagnostics):
        self.diagnostics = diagnostics
        super().__init__("geometry_violation", "Preview rejected edits", diagnostics.model_dump())


class PSD2LiveRigError(PSD2LiveError):
    def __init__(self, message: str, report: RigRunReport):
        self.report = report
        super().__init__(message)


@dataclass
class MCPCallResult:
    operation: str
    data: dict[str, Any]
    images: list[bytes]


def _error(error, fallback="operation_failed"):
    if not isinstance(error, dict):
        return PSD2LiveOperationError(fallback, str(error or fallback))
    details = dict(error)
    for key in ("data", "details"):
        if isinstance(error.get(key), dict):
            details.update(error[key])
    return PSD2LiveOperationError(error.get("code", fallback),
                                  error.get("message", fallback), details)


def _frames(response):
    if "text/event-stream" not in response.headers.get("content-type", "").lower():
        yield json.loads(response.read())
        return
    lines = []
    for line in response.iter_lines():
        if line.startswith("data:"):
            lines.append(line[5:].lstrip(" "))
        elif not line and lines:
            yield json.loads("\n".join(lines))
            lines.clear()
    if lines:
        yield json.loads("\n".join(lines))


def _decode(operation, result):
    content = result.get("content", [])
    payload = result.get("structuredContent")
    try:
        if payload is None:
            text = next(item["text"] for item in content if item["type"] == "text")
            payload = json.loads(text)
        images = [base64.b64decode(item["data"], validate=True)
                  for item in content if item["type"] == "image"]
    except (ValueError, KeyError, TypeError, StopIteration) as exc:
        raise PSD2LiveError(f"{operation}: invalid MCP content") from exc
    if not isinstance(payload, dict) or payload.get("ok") is not True or result.get("isError"):
        raise _error(payload.get("error") if isinstance(payload, dict) else payload)
    data = payload.get("data")
    if not isinstance(data, dict):
        raise PSD2LiveError(f"{operation}: expected object data")
    return MCPCallResult(payload.get("operation", operation), data, images)


class PSD2LiveMCPClient:
    def __init__(self, endpoint=None, token=None, *, timeout_seconds=30.0,
                 job_poll_timeout_ms=20000, max_job_wait_seconds=180.0):
        endpoint = endpoint or os.getenv("PSD2LIVE_MCP_ENDPOINT", "").strip()
        local_token = None
        if token is None:
            token = os.getenv("PSD2LIVE_MCP_TOKEN", "").strip()
            if not token and (not endpoint or is_local_mcp_endpoint(endpoint)):
                local_endpoint, local_token = discover_local_psd2live_mcp()
                endpoint = endpoint or local_endpoint
        self.endpoint = endpoint or "http://127.0.0.1:23871/mcp"
        if local_token and is_local_mcp_endpoint(self.endpoint):
            token = local_token
        if not token or not token.strip():
            raise PSD2LiveConfigError("PSD2LIVE_MCP_TOKEN is required")
        self._config = RigConfig(timeout_seconds=timeout_seconds,
                                 job_poll_timeout_ms=job_poll_timeout_ms,
                                 max_job_wait_seconds=max_job_wait_seconds)
        self._http = httpx.Client(timeout=timeout_seconds, trust_env=False, headers={
            "Authorization": f"Bearer {token.strip()}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        })
        self._seq = 0
        self.tools = set()
        self.mode = None
        self.state = None
        self.project_id = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._http.close()

    def _rpc(self, method, params, *, notify=False, timeout=None):
        body = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notify:
            self._seq += 1
            body["id"] = self._seq
        try:
            with self._http.stream("POST", self.endpoint, json=body,
                                   timeout=timeout or self._config.timeout_seconds) as response:
                response.raise_for_status()
                if session := response.headers.get("Mcp-Session-Id"):
                    self._http.headers["Mcp-Session-Id"] = session
                if notify:
                    return
                for frame in _frames(response):
                    if not isinstance(frame, dict) or frame.get("id") != body["id"]:
                        continue
                    if "error" in frame:
                        raise _error(frame["error"])
                    if frame.get("jsonrpc") == "2.0" and isinstance(frame.get("result"), dict):
                        return frame["result"]
                    break
        except (httpx.HTTPError, ValueError) as exc:
            raise PSD2LiveError(f"{method}: {exc}") from exc
        raise PSD2LiveError(f"{method}: missing or invalid JSON-RPC response")

    def initialize(self):
        if self.mode:
            return self.mode
        info = self._rpc("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "wt-live2d", "version": "0.1.0"},
        })
        if version := info.get("protocolVersion"):
            self._http.headers["MCP-Protocol-Version"] = version
        self._rpc("notifications/initialized", {}, notify=True)
        params = {}
        while True:
            page = self._rpc("tools/list", params)
            if not isinstance(page.get("tools"), list):
                raise PSD2LiveError("tools/list: missing tools array")
            for tool in page["tools"]:
                if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
                    raise PSD2LiveError("tools/list: invalid tool descriptor")
                self.tools.add(tool["name"])
            if not page.get("nextCursor"):
                break
            params = {"cursor": page["nextCursor"]}
        families = {name for name in self.tools if "_" not in name}
        core = families or "workspace_call" in self.tools or self.tools <= _DIRECT
        self.mode = "core" if core else "full"
        return self.mode

    def _invoke(self, operation, request, wait_ms=None, timeout=None):
        name = operation
        args = {"request": request}
        if self.mode == "core" and operation not in _DIRECT:
            domain, _, op = operation.partition("_")
            if domain in self.tools:
                name = domain
                args["op"] = op
            else:
                name = "workspace_call"
                args["operation"] = operation
        if self.mode == "core" and wait_ms is not None:
            args["wait_ms"] = wait_ms
        result = self._rpc("tools/call", {"name": name, "arguments": args}, timeout=timeout)
        return _decode(operation, result)

    def _wait(self, operation, result):
        job = result.data
        job_id = job.get("id")
        if not str(job_id).startswith("job-") or "terminal" not in job:
            return result
        deadline = time.monotonic() + self._config.max_job_wait_seconds
        while job.get("terminal") is False:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PSD2LiveOperationError("job_timeout", str(job_id), job)
            poll = min(self._config.job_poll_timeout_ms, max(1, int(remaining * 1000)))
            try:
                reply = self._invoke("job_wait", {"id": job_id, "timeout_ms": poll},
                                     timeout=min(remaining, self._config.timeout_seconds))
            except PSD2LiveError as exc:
                if time.monotonic() >= deadline:
                    raise PSD2LiveOperationError("job_timeout", str(job_id), job) from exc
                raise
            job = reply.data
            result.images.extend(reply.images)
            if time.monotonic() > deadline:
                raise PSD2LiveOperationError("job_timeout", str(job_id), job)
        if job.get("terminal") is not True or job.get("status") != "completed":
            raise _error(job.get("error") or job, f"job_{job.get('status', 'invalid')}")
        value = job.get("result")
        if not isinstance(value, dict):
            raise PSD2LiveError(f"{job_id}: invalid job result")
        if "ok" in value and ("data" in value or "error" in value):
            value = _decode(operation, {"structuredContent": value}).data
        return MCPCallResult(operation, value, result.images)

    def call(self, operation, request=None, *, include_context=False,
             with_request_id=False, wait_ms=None) -> MCPCallResult:
        self.initialize()
        body = dict(request or {})
        if include_context:
            if self.project_id is not None:
                body["project_id"] = self.project_id
            if self.state is not None:
                body.setdefault("state", self.state)
        if with_request_id:
            body["request_id"] = str(uuid4())
        result = self._wait(operation, self._invoke(operation, body, wait_ms))
        if operation == "project_import_psd":
            self.state = self.project_id = None
        for key in ("project", "context", None):
            context = result.data.get(key) if key else result.data
            if isinstance(context, dict):
                self.project_id = context.get("project_id", self.project_id)
                self.state = context.get("state", self.state)
        return result

    def overview(self, limit=200):
        return self.call("workspace_overview", {"limit": limit})

    def inspect(self, scope="project", target=None):
        request = {"scope": scope}
        if target is not None:
            request["target"] = target
        return self.call("workspace_inspect", request)

    def list_operations(self, domain=None, query=None):
        request = {k: v for k, v in (("domain", domain), ("query", query)) if v is not None}
        return self.call("workspace_list_operations", request)

    def get_operation(self, operation_id):
        return self.call("workspace_get_operation", {"id": operation_id})

    def _edit(self, operation, request, state, *, with_request_id=True):
        if state is not None:
            request["state"] = state
        return self.call(operation, request, include_context=True, with_request_id=with_request_id)

    def preview_edits(self, edits: list[EditStep], state=None) -> PreviewDiagnostics:
        request = {"edits": [EditStep.model_validate(edit).model_dump() for edit in edits]}
        data = self._edit("workspace_preview_edits", request, state).data
        nested = data.get("diagnostics", {})
        if not isinstance(nested, dict):
            raise PSD2LiveError("workspace_preview_edits: invalid preview diagnostics")
        diagnostics = {**data, **nested}
        if not PreviewDiagnostics.model_fields.keys() & diagnostics.keys():
            raise PSD2LiveError("workspace_preview_edits: missing preview diagnostics")
        return PreviewDiagnostics.model_validate({
            key: diagnostics[key] for key in PreviewDiagnostics.model_fields if key in diagnostics
        })

    def apply_edits(self, edits, summary, state=None, *, preview_first=True) -> MCPCallResult:
        state = self.state if state is None else state
        if preview_first:
            diagnostics = self.preview_edits(edits, state)
            if diagnostics.violations:
                raise PSD2LiveGeometryError(diagnostics)
        request = {"edits": [EditStep.model_validate(edit).model_dump() for edit in edits],
                   "summary": summary}
        return self._edit("workspace_apply_edits", request, state)

    def checkpoint(self, label, state=None) -> str:
        data = self._edit("history_checkpoint", {"summary": label}, state).data
        node = (data.get("history_node_id") or data.get("node_id")
                or data.get("checkpoint_id") or data.get("id"))
        if not node:
            raise PSD2LiveError("history_checkpoint: missing node ID")
        return node

    def rollback(self, node_id, state=None) -> MCPCallResult:
        return self._edit("history_checkout", {"node_id": node_id}, state)
