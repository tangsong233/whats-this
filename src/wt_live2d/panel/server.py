"""Loopback HTTP interface and static studio assets."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
from pathlib import Path
from queue import Empty
import re
import shutil
import sys
from threading import BoundedSemaphore, Thread
from urllib.parse import parse_qs, quote, unquote, urlsplit
from uuid import uuid4

from PIL import Image
from pydantic import ValidationError

from .jobs import Conflict, PanelState, local_file, save_plan
from ..postprocess.psd_builder import WRITER
from ..schema.split import SplitPlan

STATIC = Path(__file__).parent / "static"
MB = 1024 ** 2
CSP = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
       "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")


class TooLarge(ValueError):
    pass


class PanelServer(ThreadingHTTPServer):
    # Windows SO_REUSEADDR can bind over another live listener.
    allow_reuse_address = sys.platform != "win32"
    thumbnails = BoundedSemaphore(2)

    def shutdown(self):
        self.state.stop()
        super().shutdown()

    def server_close(self):
        self.state.stop()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, *args):
        # Never send user-controlled URLs, filenames or payloads to stderr.
        return

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def respond(self, data, code=200):
        content = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def body(self, limit):
        size = int(self.headers.get("Content-Length", "0"))
        if size < 0 or "Transfer-Encoding" in self.headers:
            raise ValueError
        if size > limit:
            raise TooLarge
        raw = self.rfile.read(size)
        if len(raw) != size:
            raise ValueError
        return raw

    def obj(self, limit=2 * MB, *, optional=False):
        raw = self.body(limit)
        if optional and not raw:
            return {}
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError
        return data

    def file(self, path, download=False, thumb=False):
        if not path.is_file():
            raise FileNotFoundError
        if path.name == "qa_report.html" and not download:
            # Older standalone reports embedded CSS. New reports have a plain body.
            html = re.sub(rb"<style>.*?</style>",
                          b'<body class="qa-document">', path.read_bytes(), count=1, flags=re.S)
            html = html.replace(b'<body class="qa-document">',
                                b'<link rel="stylesheet" href="/static/styles.css"><body class="qa-document">', 1)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if thumb and not download and path.suffix.lower() == ".png":
            with self.server.thumbnails, Image.open(path) as image:
                image.thumbnail((384, 384))
                output = BytesIO()
                image.save(output, "PNG")
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(output.tell()))
            self.end_headers()
            self.wfile.write(output.getvalue())
            return
        with path.open("rb") as data:
            size = path.stat().st_size
            self.send_response(200)
            kind = {".js": "text/javascript", ".css": "text/css", ".html": "text/html"}.get(path.suffix)
            self.send_header("Content-Type", kind or mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(size))
            if download:
                self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(path.name))
            self.end_headers()
            shutil.copyfileobj(data, self.wfile)

    def events(self):
        state = self.server.state
        with state.subscribe() as events:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            while not state.stopping:
                try:
                    item = events.get(timeout=10)
                except Empty:
                    item = ("ping", {})
                if item is None:
                    return
                event, data = item
                payload = json.dumps(data, ensure_ascii=False)
                self.wfile.write(f"event: {event}\ndata: {payload}\n\n".encode())
                self.wfile.flush()

    def image_body(self, query=""):
        mime = self.headers.get_content_type()
        if mime == "application/json":
            data = self.obj(44 * MB)
            encoded = data.get("base64", data.get("data"))
            if not isinstance(encoded, str):
                raise ValueError
            raw = base64.b64decode(encoded.split(",")[-1], validate=True)
        elif mime.startswith("image/") or mime == "application/octet-stream":
            raw = self.body(32 * MB)
            data = {k: v[0] for k, v in parse_qs(query, keep_blank_values=True).items()}
        else:
            raise ValueError
        if len(raw) > 32 * MB:
            raise TooLarge
        return raw, data

    def upload(self, root, kind):
        if kind == "source":
            raw, _ = self.image_body()
            try:
                with Image.open(BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as img:
                    img.verify()
                with Image.open(BytesIO(raw)) as img:
                    if img.width * img.height > 64_000_000:
                        raise TooLarge
                    image = img.convert("RGBA")
            except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
                raise ValueError("图片损坏或格式无效") from exc
            name = "source.png"
            info = dict(width=image.width, height=image.height)
        else:
            raw = self.body(256 * MB)
            if not raw.startswith(b"8BPS"):
                raise ValueError("缺少 PSD 文件头")
            name = "input.psd"
            info = dict(size=len(raw))
        target = local_file(root, name)
        tmp = root / ("." + uuid4().hex)
        try:
            with tmp.open("xb") as stream:
                if kind == "source":
                    image.save(stream, "PNG")
                else:
                    stream.write(raw)
            with self.server.state.lock:
                self.server.state.idle()
                tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
        self.respond(dict(info, url=f"/api/projects/{root.name}/files/{name}"))

    def dispatch(self):
        state = self.server.state
        method = self.command
        if method != "GET":
            origins = self.headers.get_all("Origin", [])
            if (self.headers.get_all("X-WT-Panel") != ["1"] or len(origins) > 1 or
                    origins and not re.fullmatch(r"http://(?:localhost|127\.0\.0\.1):[0-9]{1,5}", origins[0])):
                raise PermissionError
        url = urlsplit(self.path)
        if url.netloc or url.scheme:
            raise ValueError
        path = unquote(url.path, errors="strict")
        route = (method, path)
        if route == ("GET", "/"):
            return self.file(STATIC / "index.html")
        if method == "GET" and path in ("/static/app.js", "/static/styles.css"):
            return self.file(STATIC / path.split("/")[-1])
        if route == ("POST", "/api/shutdown"):
            with state.lock:
                state.idle()
                state.stop()
            try:
                self.respond({"stopping": True})
                self.wfile.flush()
            finally:
                Thread(target=self.server.shutdown, daemon=True).start()
            return
        if route == ("GET", "/api/health"):
            with state.lock:
                return self.respond(dict(python=sys.version.split()[0], node=bool(shutil.which("node")),
                                         ag_psd=(WRITER.parent / "node_modules/ag-psd/package.json").is_file(),
                                         projects_root=str(state.root), config=state.config.public(),
                                         active_job=state.active.model_dump() if state.active else None))
        if route == ("GET", "/api/config"):
            return self.respond(state.config.public())
        if route == ("POST", "/api/config"):
            return self.respond(state.configure(self.obj()))
        if route == ("POST", "/api/probe/image"):
            return self.respond(state.probe_image(self.obj(optional=True)))
        if route == ("POST", "/api/probe/planner"):
            return self.respond(state.probe_planner(self.obj(optional=True)))
        if route == ("POST", "/api/discover/psd2live"):
            return self.respond(state.discover_psd2live())
        if route == ("POST", "/api/probe/psd2live"):
            return self.respond(state.probe_psd2live())
        if route == ("GET", "/api/events"):
            return self.events()
        if route == ("GET", "/api/jobs"):
            return self.respond(dict(jobs=state.records()))
        if method == "GET" and path.startswith("/api/jobs/"):
            with state.lock:
                job = state.jobs.get(path.removeprefix("/api/jobs/"))
                if not job:
                    raise FileNotFoundError
                return self.respond(job.model_dump())
        if route == ("GET", "/api/projects"):
            return self.respond(dict(projects=state.projects()))
        if route == ("POST", "/api/projects"):
            name = self.obj().get("project_id")
            if not isinstance(name, str):
                raise ValueError
            return self.respond(dict(project_id=state.project(name, True).name), 201)
        match = re.fullmatch(r"/api/projects/([^/]+)/(.*)", path)
        if not match:
            raise FileNotFoundError
        name, resource = match.groups()
        root = state.project(name)
        if method == "GET" and resource.startswith("files/"):
            query = parse_qs(url.query)
            return self.file(local_file(root, resource[6:]), "1" in query.get("download", []),
                             "1" in query.get("thumb", []))
        if method == "GET" and resource == "state":
            return self.respond(state.snapshot(root))
        if method == "POST" and resource in ("source", "psd"):
            return self.upload(root, resource)
        if method == "POST" and resource == "seethrough/unpack":
            return self.respond(state.unpack_seethrough(root, self.body(256 * MB)))
        if method == "POST" and resource == "package-vts":
            data = self.obj(optional=True)
            if data.keys() - {"mode", "model_name", "pack_zip"}:
                raise ValueError
            return self.respond(state.package_vts(root, **data))
        if method == "POST" and resource == "grid-pack":
            data = self.obj(optional=True)
            if data.keys() - {"preset", "layer_ids"}:
                raise ValueError
            return self.respond(state.export_grid(root, **data))
        if method == "POST" and resource in ("prompt-pack", "layers/import", "nine-view/import", "grid/import"):
            if resource == "prompt-pack":
                data = self.obj(optional=True)
                if data.keys() - {"layer_ids"}:
                    raise ValueError
                return self.respond(state.export_pack(root, layer_ids=data.get("layer_ids")))
            raw, data = self.image_body(url.query)
            try:
                if resource == "grid/import":
                    return self.respond(state.import_grid(
                        root, raw, sheet_id=data.get("sheet_id"), filename=data.get("filename"),
                        preset=data.get("preset", "core_face"), matte_mode=data.get("matte", "auto")))
                if resource == "nine-view/import":
                    return self.respond(state.import_nine_view(root, raw, view_key=data.get("view", "auto"),
                                                               filename=data.get("filename")))
                result = state.import_layer(root, raw, part_id=data.get("part_id"), filename=data.get("filename"),
                                            matte_mode=data.get("matte", "auto"), placement=data.get("placement", "auto"))
            except ValidationError:
                raise
            except ValueError as exc:
                if "64 million pixels" in str(exc):
                    raise TooLarge from exc
                return self.respond({"error": state.config.redact(str(exc))}, 400)
            return self.respond(result)
        if method == "PUT" and resource == "plan":
            plan = SplitPlan.model_validate(self.obj())
            with state.lock:
                state.idle()
                save_plan(root, plan)
            return self.respond(plan.model_dump())
        if method == "POST" and resource == "jobs":
            data = self.obj()
            action = data.pop("action", None)
            options = data.pop("options", data)
            if options is not data and data:
                raise ValueError
            return self.respond(state.submit(root, action, options), 202)
        raise FileNotFoundError

    def handle_panel(self):
        try:
            self.dispatch()
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except PermissionError:
            self.respond({"error": "拒绝访问"}, 403)
        except FileNotFoundError:
            self.respond({"error": "项目或文件不存在"}, 404)
        except (FileExistsError, Conflict):
            self.respond({"error": "项目已存在或任务正在执行"}, 409)
        except TooLarge:
            self.respond({"error": "文件或像素数超限"}, 413)
        except ValidationError as exc:
            self.respond({"error": f"{exc.title} 参数校验失败"}, 400)
        except (ValueError, OverflowError, RecursionError):
            self.respond({"error": "请求参数、文件格式或路径无效"}, 400)
        except OSError as exc:
            self.respond({"error": f"文件操作失败 ({exc.errno})"}, 500)

    do_GET = do_POST = do_PUT = do_DELETE = handle_panel


def create_panel_server(host="127.0.0.1", port=8780, *, projects_root="work/panel_projects", state=None):
    server = PanelServer((host, port), Handler, bind_and_activate=False)
    server.state = state or PanelState(projects_root)
    try:
        server.server_bind()
        server.server_activate()
    except Exception:
        server.server_close()
        raise
    return server
