"""In-memory session, serialized pipeline execution and event fan-out."""
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path, PureWindowsPath
from queue import Queue
import re
from threading import RLock, Thread
from typing import Literal
from urllib.parse import quote, urlsplit
from uuid import uuid4

from PIL import Image
from pydantic import Field, field_validator

from ..orchestrator import pipeline
from ..rigging.psd2live_mcp import PSD2LiveMCPClient, PSD2LiveError
from ..schema.project import Contract
from ..schema.qa import QAConfig
from ..schema.rig import RigConfig
from ..schema.split import SplitPlan
from ..splitters.gemini_client import GoogleGenAIAdapter
from ..splitters.nb3_splitter import plan_with_gemini


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


class Conflict(Exception):
    """The resource is currently in use."""


class PanelRuntimeConfig(Contract):
    gemini_api_key: str | None = Field(default=None, repr=False, exclude=True)
    gemini_planner_model: str = "gemini-4-neon"
    gemini_image_model: str = "gemini-nano-banana-3"
    psd2live_endpoint: str = "http://127.0.0.1:23871/mcp"
    psd2live_token: str | None = Field(default=None, repr=False, exclude=True)

    @field_validator("psd2live_endpoint")
    @classmethod
    def local_endpoint(cls, value):
        url = urlsplit(value)
        if (url.scheme != "http" or url.hostname not in ("localhost", "127.0.0.1", "::1")
                or url.username is not None or url.query or url.fragment or not url.port):
            raise ValueError("请填写本机 HTTP MCP 地址和端口")
        return value

    def public(self):
        result = self.model_dump()
        for key in ("gemini_api_key", "psd2live_token"):
            value = getattr(self, key)
            result[key + "_set"] = bool(value)
            result[key + "_prefix"] = value[:6] + "..." if value and len(value) > 6 else ""
        return result

    def redact(self, message):
        for key in (self.gemini_api_key, self.psd2live_token):
            if key:
                message = message.replace(key, "[已隐藏]")
        return message


class Options(Contract):
    mode: Literal["preset", "dynamic"] = "preset"
    intent: str = ""
    backend: Literal["nb3", "seethrough"] = "nb3"
    layer_ids: list[str] | None = None
    apose: bool = False
    nine_view: bool = False
    native_alpha: bool = True
    force: bool = False
    enable_edge_refine: bool = True
    enable_face_clean: bool = True
    build_psd: bool = True
    max_shift: int | None = Field(default=None, ge=0)
    rig: bool = False
    modifiers: str = "recommended"
    simulation_presets: list[str] = []
    export_targets: list[str] = ["cmo3", "moc3"]
    rig_targets: list[str] = ["cmo3", "moc3"]
    render_poses: bool = True
    save_project: bool = True
    qa: bool = False
    use_visual_review: bool = False
    live_repair: bool = False
    psd_source: Literal["auto", "input", "model"] = "auto"


class JobRecord(Contract):
    job_id: str = Field(default_factory=lambda: uuid4().hex)
    project_id: str
    action: Literal["plan", "split", "refine", "rig", "qa", "run"]
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    started_at: str = Field(default_factory=now)
    finished_at: str | None = None
    stage: str = "queued"
    progress: int = Field(default=0, ge=0, le=100)
    logs: list[dict] = []
    error: str | None = None
    summary: dict = {}


def project_name(name):
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", name)
            or ".." in name or name.endswith(".") or PureWindowsPath(name).is_reserved()):
        raise ValueError("项目 ID 无效")
    return name


def local_file(root, relative):
    parts = relative.split("/")
    if any(not p or p.startswith(".") or p.endswith((" ", ".")) or
           re.search(r'[:\\\x00-\x1f*?"<>|]', p) or PureWindowsPath(p).is_reserved() for p in parts):
        raise ValueError("文件路径无效")
    path = root
    for part in parts:
        path /= part
        if path.is_symlink() or path.is_junction():
            raise PermissionError
    if not path.resolve().is_relative_to(root.resolve()):
        raise PermissionError
    return path


def save_plan(root, plan):
    local_file(root, "plan.json").write_text(plan.model_dump_json(indent=2) + "\n",
                                             encoding="utf-8", newline="\n")


class SessionClient:
    """Sanitize provider failures before split/rollback handlers persist them."""

    def __init__(self, client, config, activity):
        self.client, self.config, self.activity = client, config, activity

    def __getattr__(self, name):
        method = getattr(self.client, name)
        if not callable(method):
            return method

        def call(*args, **kwargs):
            self.activity(name, args)
            try:
                return method(*args, **kwargs)
            except Exception as exc:
                clean = self.config.redact(str(exc))
                if clean == str(exc):
                    raise
                raise PSD2LiveError(clean) from None
        return call


class PanelState:
    def __init__(self, projects_root, *, gemini_factory=None, mcp_client_factory=None):
        self.root = Path(projects_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = PanelRuntimeConfig()
        self.gemini_factory = gemini_factory
        self.mcp_client_factory = mcp_client_factory
        self.lock = RLock()
        self.jobs = {}
        self.active = None
        self.listeners = set()
        self.stopping = False

    def configure(self, updates):
        with self.lock:
            data = {k: getattr(self.config, k) for k in PanelRuntimeConfig.model_fields}
            for key, clear in (("gemini_api_key", "clear_gemini_key"),
                               ("psd2live_token", "clear_psd2live_token")):
                remove = updates.pop(clear, False)
                if type(remove) is not bool:
                    raise ValueError("清除选项必须为布尔值")
                value = updates.get(key)
                if remove:
                    updates[key] = None
                elif value is None or isinstance(value, str) and not value.strip():
                    updates.pop(key, None)
                elif isinstance(value, str):
                    updates[key] = value.strip()
            cfg = PanelRuntimeConfig.model_validate(data | updates)
            public = json.dumps(cfg.model_dump(), ensure_ascii=False)
            if any(s and len(s) > 6 and s in public for s in (cfg.gemini_api_key, cfg.psd2live_token)):
                raise ValueError("请勿在公开配置中填写密钥")
            self.config = cfg
            return cfg.public()

    def project(self, name, create=False):
        path = local_file(self.root, project_name(name))
        if create:
            path.mkdir()
        if not path.is_dir() or path.resolve().name != name:
            raise FileNotFoundError
        return path

    def projects(self):
        result = []
        for item in sorted(self.root.iterdir()):
            try:
                root = self.project(item.name)
                result.append(dict(project_id=root.name, has_source=local_file(root, "source.png").is_file(),
                                   has_psd=any(local_file(root, p).is_file() for p in ("model.psd", "input.psd"))))
            except (ValueError, FileNotFoundError, PermissionError):
                continue  # Ignore unrelated or unsafe entries in the project directory.
        return result

    def records(self, name=None):
        with self.lock:
            return [j.model_dump() for j in reversed(self.jobs.values()) if not name or j.project_id == name]

    def snapshot(self, root):
        name = root.name
        result = dict(project_id=name, source=None, jobs=self.records(name)[:20])
        files = {}
        for item in root.rglob("*"):
            rel = item.relative_to(root).as_posix()
            try:
                path = local_file(root, rel)
                if path.is_file():
                    stat = path.stat()
                    files[rel] = dict(path=rel, size=stat.st_size,
                                      url=f"/api/projects/{name}/files/{quote(rel)}?v={stat.st_mtime_ns}")
            except (PermissionError, ValueError, FileNotFoundError):
                continue  # Exclude private files and temporary writer artifacts.
        result["artifacts"] = list(files.values())
        result["psd"] = {k: files.get(k + ".psd") for k in ("input", "model")}
        if "source.png" in files:
            with Image.open(root / "source.png") as image:
                result["source"] = dict(files["source.png"], width=image.width, height=image.height)
        for key in ("plan", "manifest", "split_report", "postprocess_report", "rig_report", "qa_report"):
            file = key + ".json"
            result[key] = json.loads((root / file).read_bytes()) if file in files else None
        failed = (result["split_report"] or {}).get("failed_layers", {})
        result["layers"] = []
        parts = (result["plan"] or {}).get("layers_front_to_back", [])
        external = (result["split_report"] or {}).get("backend") == "seethrough"
        if external:
            parts = (result["manifest"] or {}).get("layers", [])
        for part in parts:
            key = part["id"]
            rel = part["image_path"] if external else f"layers/{key}.png"
            url = files.get(rel, {}).get("url")
            status = "failed" if key in failed else "ready" if url else "pending"
            result["layers"].append(dict(id=key, name=part["name"], status=status,
                                         url=url, thumbnail_url=url + "&thumb=1" if url else None,
                                         error=failed.get(key)))
        return result

    @contextmanager
    def subscribe(self):
        events = Queue(maxsize=256)
        with self.lock:
            if self.stopping:
                raise Conflict("服务正在关闭")
            self.listeners.add(events)
            events.put(("snapshot", {"jobs": self.records()}))
        try:
            yield events
        finally:
            with self.lock:
                self.listeners.discard(events)

    def broadcast(self, event, data):
        with self.lock:
            for events in self.listeners.copy():
                if events.qsize() >= events.maxsize - 1:
                    # Disconnect a stalled consumer. EventSource reconnects with a fresh snapshot.
                    self.listeners.discard(events)
                    events.put_nowait(None)
                else:
                    events.put_nowait((event, data))

    def stop(self):
        with self.lock:
            self.stopping = True
            self.broadcast("ping", {})

    def idle(self):
        if self.active or self.stopping:
            raise Conflict("已有任务在运行或服务正在关闭")

    def submit(self, root, action, options):
        with self.lock:
            self.idle()
            job = JobRecord(project_id=root.name, action=action)
            opts = Options.model_validate(options)
            cfg = self.config
            if any(s and len(s) > 6 and s in opts.intent for s in (cfg.gemini_api_key, cfg.psd2live_token)):
                raise ValueError("请勿在意图中填写密钥")
            self.active = job
            self.jobs[job.job_id] = job
            if len(self.jobs) > 100:
                del self.jobs[next(iter(self.jobs))]
            data = job.model_dump()
            self.broadcast("job_update", data)
            Thread(target=self._worker, args=(root, job, opts, cfg), daemon=False).start()
            return data

    def _worker(self, root, job, opts, cfg):
        def update(stage, progress, message):
            with self.lock:
                job.stage, job.progress = stage, max(progress, job.progress)
                log = dict(job_id=job.job_id, project_id=root.name, timestamp=now(), message=cfg.redact(message))
                job.logs.append(log)
                self.broadcast("log", log)
                self.broadcast("job_update", job.model_dump(exclude={"logs"}))

        with self.lock:
            job.status = "running"
            update(job.action, 3, f"开始 {job.action}")
        try:
            for path in root.rglob("*"):
                if path.is_symlink() or path.is_junction():
                    raise ValueError("项目目录含链接，已拒绝执行")
            with ExitStack() as stack:
                summary = self._execute(root, job.action, opts, cfg, stack, update)
            error = None
        except Exception as exc:
            summary = {}
            error = cfg.redact(str(exc) or type(exc).__name__)[:1500]
        with self.lock:
            job.error, job.summary, job.finished_at = error, summary, now()
            job.status = "failed" if error else "completed"
            self.active = None
            update(job.status, job.progress if error else 100, error or "执行完成")

    def _mcp(self, cfg, stack, timeout):
        if self.mcp_client_factory:
            client = self.mcp_client_factory(cfg, timeout_seconds=timeout)
        else:
            client = PSD2LiveMCPClient(cfg.psd2live_endpoint, cfg.psd2live_token or "",
                                       timeout_seconds=timeout)
        if hasattr(client, "close"):
            stack.callback(client.close)
        return client

    def probe_psd2live(self):
        cfg = self.config
        result = dict(reachable=False, ok=False, mode=None, project_id=None, state=None, error=None)
        try:
            with ExitStack() as stack:
                client = self._mcp(cfg, stack, 3)
                result["mode"] = client.initialize()
                result["reachable"] = True
                client.overview()
                result.update(project_id=client.project_id, state=client.state)
            result["ok"] = True
        except Exception as exc:
            result["error"] = str(exc) or type(exc).__name__
        return {k: cfg.redact(v) if isinstance(v, str) else v for k, v in result.items()}

    def _execute(self, root, action, opt, cfg, stack, update):
        source, plan_path = root / "source.png", root / "plan.json"
        manifest = root / "manifest.json"
        count = 0
        total = len(opt.layer_ids or []) or 59

        def activity(method, args):
            nonlocal count
            if method == "generate_image":
                count += 1
                update("split", min(70, 10 + count * 60 // total), f"生成图像 · 第 {count} 次请求")
            elif method == "plan_json":
                update("gemini", 8, "请求 Gemini 结构化分析")
            else:
                operation = args[0] if method == "call" and args else method
                update("qa" if action == "qa" else "rig", 78, f"PSD2Live · {operation}")

        def gemini():
            if self.gemini_factory:
                adapter = self.gemini_factory(cfg)
            else:
                if not cfg.gemini_api_key:
                    raise ValueError("请在设置中填写 Gemini API 密钥")
                adapter = GoogleGenAIAdapter(api_key=cfg.gemini_api_key)
                stack.callback(adapter.client.close)
            return SessionClient(adapter, cfg, activity)

        def optional(name):
            path = root / name
            return path if path.is_file() else None

        if action in ("plan", "split", "run") and not source.is_file():
            raise ValueError("请先上传原画")
        planning = dict(mode=opt.mode, intent=opt.intent, planner_model=cfg.gemini_planner_model)
        if action == "plan" or (action == "split" and not plan_path.exists() and opt.mode == "preset"):
            plan = plan_with_gemini(gemini() if opt.mode == "dynamic" else None, source, **planning)
            save_plan(root, plan)
            if action == "plan":
                return {"layers": len(plan.layers_front_to_back)}
        images = dict(nine_view=opt.nine_view, native_alpha=opt.native_alpha,
                      image_model=cfg.gemini_image_model)
        if action == "split":
            plan = SplitPlan.model_validate_json(plan_path.read_bytes())
            total = len(opt.layer_ids or plan.layers_front_to_back)
            client = gemini() if opt.backend == "nb3" or opt.nine_view else None
            split = pipeline.run_split_stage(client, source, plan, root, backend=opt.backend,
                                             layer_ids=opt.layer_ids, force=opt.force, **images)
            if split.failed_layers:
                raise RuntimeError(f"拆件失败 · {split.failed_layers}")
            return dict(generated=len(split.generated_layers), cached=len(split.skipped_cached_layers))

        refine = dict(enable_edge_refine=opt.enable_edge_refine, enable_face_clean=opt.enable_face_clean,
                      build_psd=opt.build_psd, max_shift=opt.max_shift)
        if action == "refine":
            spec = pipeline.read_manifest(manifest)
            for path in [spec.reference_image, *(layer.image_path for layer in spec.layers)]:
                if not (root / path).resolve().is_relative_to(root):
                    raise ValueError("清单引用了项目外的文件")
            update("refine", 30, "对齐、回填并生成差异图")
            report = pipeline.run_refine_pipeline(manifest, root, **refine)
            return report.model_dump(include={"mae_before", "mae_after"})

        needs_rig = action == "rig" or (action == "run" and opt.rig)
        mcp = None
        if needs_rig or (action == "qa" and opt.live_repair):
            mcp = SessionClient(self._mcp(cfg, stack, 30), cfg, activity)
        qa_cfg = QAConfig(use_visual_review=opt.use_visual_review, reviewer_model=cfg.gemini_planner_model)
        refs = dict(reference_image_path=optional("source.png"),
                    postprocess_report_path=optional("postprocess_report.json"),
                    nine_view_sheet_path=optional("nine_view/nine_view_sheet.png"))
        if action == "qa":
            report = pipeline.run_qa_stage(root, config=qa_cfg, rig_report_path=optional("rig_report.json"),
                                           mcp_client=mcp, gemini_client=gemini() if opt.use_visual_review else None,
                                           **refs)
            if not report.passed:
                raise RuntimeError(report.summary)
            return dict(passed=True, rounds=report.rounds_executed)
        rig_cfg = RigConfig(modifiers=opt.modifiers, simulation_presets=opt.simulation_presets,
                            export_targets=opt.rig_targets if action == "run" else opt.export_targets,
                            render_poses=opt.render_poses, save_project=opt.save_project)
        if action == "rig":
            psd = (optional("model.psd") or optional("input.psd")) if opt.psd_source == "auto" else optional(
                opt.psd_source + ".psd")
            if not psd:
                raise ValueError("请先精修生成或上传 PSD")
            report = pipeline.run_rig_stage(psd, root, config=rig_cfg, client=mcp, qa=opt.qa,
                                            qa_config=qa_cfg, **refs,
                                            qa_client=gemini() if opt.qa and opt.use_visual_review else None)
            if any(item.errors for item in report.exports):
                raise RuntimeError("部分导出失败，请查看建模报告")
            return dict(exports=len(report.exports), state=report.final_state)
        report = pipeline.run_end_to_end_pipeline(
            source, root, client=gemini(), apose=opt.apose, rig=opt.rig, rig_config=rig_cfg,
            rig_client=mcp, qa=opt.qa, qa_config=qa_cfg, **planning, **images, **refine)
        return report.model_dump(include={"mae_before", "mae_after"})
