"""In-memory session, serialized pipeline execution and event fan-out."""
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path, PureWindowsPath
from queue import Queue
import re
from threading import RLock, Thread
from typing import Literal
from urllib.parse import quote
from uuid import uuid4

from PIL import Image
from pydantic import Field, field_validator

from ..orchestrator import pipeline
from ..postprocess.psd_builder import staging_directory
from ..splitters import grid_pack, seethrough_adapter
from ..rigging import psd2live_mcp
from ..rigging.moc3_inspector import inspect_texture_bleed, parse_moc3
from ..rigging.vts_packager import package_vts_bundle_atomic_replace, resolve_face_box, validate_model_name
from ..rigging.psd2live_mcp import PSD2LiveMCPClient, PSD2LiveError
from ..schema.project import Contract
from ..schema.qa import QAConfig
from ..schema.rig import RigConfig
from ..schema.split import SplitPlan
from ..splitters.gemini_client import (
    GeminiRestImageAdapter, GoogleGenAIAdapter, OpenAICompatImageAdapter, OpenAICompatPlannerAdapter, _gateway_root,
)
from ..splitters.base import write_json
from ..splitters.prompt_pack import (
    build_nine_view_entries, build_prompt_entries, export_prompt_pack, import_layer_image, import_nine_view_image,
)
from ..splitters.nb3_splitter import plan_with_gemini


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


class Conflict(Exception):
    """The resource is currently in use."""


class PanelRuntimeConfig(Contract):
    gemini_vertexai: bool = False
    planner_backend: Literal["gemini", "openai_compat"] = "gemini"
    planner_base_url: str = "http://127.0.0.1:3425/v1"
    planner_api_key: str | None = Field(default=None, repr=False, exclude=True)
    planner_model: str = "auto/gemini-3.5-flash"
    image_backend: Literal["gemini", "openai_images", "gemini_rest"] = "gemini"
    image_base_url: str = "http://127.0.0.1:8000/v1"
    image_api_key: str | None = Field(default=None, repr=False, exclude=True)
    image_model: str = "nano3"
    image_cooldown_seconds: float = Field(default=15.0, ge=0.0, le=300.0)
    gemini_api_key: str | None = Field(default=None, repr=False, exclude=True)
    gemini_planner_model: str = "gemini-4-neon"
    gemini_image_model: str = "gemini-nano-banana-3"
    psd2live_endpoint: str = "http://127.0.0.1:23871/mcp"
    psd2live_token: str | None = Field(default=None, repr=False, exclude=True)

    seethrough_python: str = ""
    seethrough_repo: str = ""

    @field_validator("seethrough_python", "seethrough_repo")
    @classmethod
    def local_path(cls, value):
        if re.search(r"[\x00-\x1f]", value):
            raise ValueError("路径不能包含控制字符")
        return value

    @field_validator("planner_base_url", "image_base_url")
    @classmethod
    def gateway(cls, value):
        return _gateway_root(value)

    @field_validator("psd2live_endpoint")
    @classmethod
    def local_endpoint(cls, value):
        if not psd2live_mcp.is_local_mcp_endpoint(value):
            raise ValueError("请填写本机 HTTP MCP 地址和端口")
        return value

    def public(self):
        result = self.model_dump()
        for key in ("gemini_api_key", "planner_api_key", "image_api_key", "psd2live_token"):
            value = getattr(self, key)
            result[key + "_set"] = bool(value)
            result[key + "_prefix"] = value[:6] + "..." if value and len(value) > 6 else ""
        return result

    def redact(self, message):
        keys = (self.gemini_api_key, self.planner_api_key, self.image_api_key, self.psd2live_token)
        for key in sorted(filter(None, keys), key=len, reverse=True):
            message = message.replace(key, "[已隐藏]")
        return message


class Options(Contract):
    vts_package: bool = False
    vts_mode: Literal["face", "mouse"] = "face"
    mode: Literal["preset", "dynamic"] = "preset"
    intent: str = ""
    backend: Literal["nb3", "nb3-grid", "seethrough"] = "nb3"
    seethrough_head_pass: bool = False
    grid_preset: Literal["core_face", "essential", "full"] = "core_face"
    layer_ids: list[str] | None = None
    apose: bool = False
    nine_view: bool = False
    native_alpha: bool = True
    force: bool = False
    enable_edge_refine: bool = True
    enable_face_clean: bool = True
    rebuild_source: bool = False
    build_psd: bool = True
    max_shift: int | None = Field(default=None, ge=0)
    canvas_margin: float = Field(default=0.0, ge=0, le=0.25)
    rig: bool = False
    modifiers: str = "recommended"
    simulation_presets: list[str] = []
    export_targets: list[str] = ["cmo3", "moc3"]
    rig_targets: list[str] = ["cmo3", "moc3"]
    back_hair_mode: Literal["SIMULATION", "CLASSIC"] = "SIMULATION"
    render_face_closeup: bool = True
    mouth_outline: bool = True
    head_strength: float = Field(default=0.52, ge=0.0, le=1.5)
    body_strength: float = Field(default=0.53, ge=0.0, le=1.5)
    bypass_gates: list[str] = Field(default_factory=list)
    bypass_reason: str | None = None
    review_include_audit_sheets: bool = False
    render_poses: bool = True
    save_project: bool = True
    qa: bool = False
    use_visual_review: bool = False
    min_visual_score: float | None = Field(default=None, ge=0, le=10)
    fail_on_export_warnings: bool = False
    live_repair: bool = False
    psd_source: Literal["auto", "input", "model"] = "auto"


def qa_reference(root, psd):
    """Only a generated PSD with matching dimensions owns the padded reference."""
    source = root / "source.png"
    padded = root / "model_reference.png"
    if psd == root / "model.psd" and psd.is_file() and padded.is_file():
        with Image.open(psd) as model, Image.open(padded) as reference:
            if model.size == reference.size:
                return padded
    return source if source.is_file() else None


def qa_config(opt, reviewer_model):
    """Panel options -> QAConfig; the visual score floor falls back to the schema default."""
    kwargs = dict(use_visual_review=opt.use_visual_review, reviewer_model=reviewer_model,
                  bypass_gates=opt.bypass_gates, bypass_reason=opt.bypass_reason,
                  review_include_audit_sheets=opt.review_include_audit_sheets,
                  allow_export_warnings=not opt.fail_on_export_warnings)
    if opt.min_visual_score is not None:
        kwargs["min_visual_score"] = opt.min_visual_score
    return QAConfig(**kwargs)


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
                error = PSD2LiveError if isinstance(exc, PSD2LiveError) else RuntimeError
                raise error(clean) from None
        return call


class PanelState:
    def __init__(self, projects_root, *, gemini_factory=None, mcp_client_factory=None, planner_factory=None,
                 image_factory=None, load_env: bool = True):
        self.root = Path(projects_root).absolute()
        if self.root.is_symlink() or self.root.is_junction():
            raise ValueError("项目根目录不能是链接")
        self.root = self.root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = PanelRuntimeConfig()
        if load_env:
            env = {
                "seethrough_python": "SEETHROUGH_PYTHON", "seethrough_repo": "SEETHROUGH_REPO",
                "planner_api_key": "WT_PLANNER_API_KEY", "gemini_api_key": "GEMINI_API_KEY",
                "psd2live_token": "PSD2LIVE_MCP_TOKEN", "planner_backend": "WT_PLANNER_BACKEND",
                "image_backend": "WT_IMAGE_BACKEND", "image_base_url": "WT_IMAGE_BASE_URL",
                "image_api_key": "WT_IMAGE_API_KEY", "image_model": "WT_IMAGE_MODEL",
                "image_cooldown_seconds": "WT_IMAGE_COOLDOWN_SECONDS",
                "planner_base_url": "WT_PLANNER_BASE_URL", "planner_model": "WT_PLANNER_MODEL",
                "gemini_vertexai": "GEMINI_VERTEXAI", "gemini_planner_model": "GEMINI_PLANNER_MODEL",
                "gemini_image_model": "GEMINI_IMAGE_MODEL", "psd2live_endpoint": "PSD2LIVE_MCP_ENDPOINT",
            }
            for key, name in env.items():
                value = os.getenv(name, "").strip()
                if value:
                    if key == "gemini_vertexai":
                        value = value.lower() in ("1", "true", "yes")
                    elif key == "image_cooldown_seconds":
                        try:
                            value = float(value)
                        except ValueError:
                            continue
                    self._initial_value(key, value)
        try:
            prefs = json.loads(self._settings_path().read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            prefs = {}
        if isinstance(prefs, dict):
            for key in self.config.model_dump().keys() & prefs.keys():
                self._initial_value(key, prefs[key])
        if load_env and self.config.psd2live_token is None:
            endpoint, token = psd2live_mcp.discover_local_psd2live_mcp()
            if token:
                self._initial_value("psd2live_token", token)
            if (endpoint and not os.getenv("PSD2LIVE_MCP_ENDPOINT", "").strip()
                    and not (isinstance(prefs, dict) and "psd2live_endpoint" in prefs)):
                self._initial_value("psd2live_endpoint", endpoint)
        self.image_factory = image_factory
        self.planner_factory = planner_factory
        self.gemini_factory = gemini_factory
        self.mcp_client_factory = mcp_client_factory
        self.lock = RLock()
        self.jobs = {}
        self.active = None
        self.listeners = set()
        self.stopping = False

    def _settings_path(self):
        path = self.root / ".studio_settings.json"
        if any(p.is_symlink() or p.is_junction() for p in (self.root, path)):
            raise PermissionError("设置路径不能是链接")
        return path

    def _initial_value(self, key, value):
        try:
            self.config = self._candidate({key: value})
        except ValueError:
            return  # Keep the previous valid value for this field.

    def _candidate(self, updates):
        data = {k: getattr(self.config, k) for k in PanelRuntimeConfig.model_fields}
        updates = updates.copy()
        for key, clear in (("planner_api_key", "clear_planner_key"),
                           ("image_api_key", "clear_image_key"),
                           ("gemini_api_key", "clear_gemini_key"),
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
        configs = (self.config, cfg)
        prefixes = {v for c in configs for k, v in c.public().items() if k.endswith("_prefix") and v}
        for value in cfg.model_dump().values():
            if not isinstance(value, str):
                continue
            if (any(c.redact(value) != value for c in configs)
                    or any(p in value or p[:-3] == value.strip() for p in prefixes)):
                raise ValueError("请勿在公开配置中填写密钥")
        return cfg

    def configure(self, updates):
        with self.lock:
            config = self._candidate(updates)
            write_json(self._settings_path(), config.model_dump())
            self.config = config
            return self.config.public()

    def probe_planner(self, overrides=None) -> dict:
        updates = {} if overrides is None else overrides
        if not isinstance(updates, dict) or updates.keys() - {
                "planner_backend", "planner_base_url", "planner_api_key", "clear_planner_key"}:
            raise ValueError("无效探测参数")
        with self.lock:
            saved = self.config
            cfg = self._candidate(updates)
        if cfg.planner_backend == "gemini":
            return dict(ok=bool(cfg.gemini_api_key), backend="gemini", vertexai=cfg.gemini_vertexai,
                        models=[cfg.gemini_planner_model], count=1,
                        error=None if cfg.gemini_api_key else "未配置 Gemini API 密钥")
        result = dict(backend="openai_compat", base_url=cfg.planner_base_url)
        try:
            client = self.planner_factory(cfg) if self.planner_factory else OpenAICompatPlannerAdapter(
                cfg.planner_base_url, cfg.planner_api_key, max_retries=0, timeout_seconds=5.0)
            return self._probe_models(client, result, saved, cfg)
        except Exception as exc:
            return self._probe_error(exc, result, saved, cfg)

    def _image_adapter(self, cfg, *, probe=False):
        if self.image_factory:
            return self.image_factory(cfg)
        adapter = OpenAICompatImageAdapter if cfg.image_backend == "openai_images" else GeminiRestImageAdapter
        if probe:
            return adapter(cfg.image_base_url, cfg.image_api_key, min_interval_seconds=0, timeout_seconds=5.0)
        return adapter(cfg.image_base_url, cfg.image_api_key, min_interval_seconds=cfg.image_cooldown_seconds)

    def probe_image(self, overrides=None) -> dict:
        updates = {} if overrides is None else overrides
        if not isinstance(updates, dict) or updates.keys() - {
                "image_backend", "image_base_url", "image_api_key", "clear_image_key"}:
            raise ValueError("无效探测参数")
        with self.lock:
            saved = self.config
            cfg = self._candidate(updates)
        if cfg.image_backend == "gemini":
            return dict(ok=bool(cfg.gemini_api_key), backend="gemini", vertexai=cfg.gemini_vertexai,
                        models=[cfg.gemini_image_model], count=1,
                        error=None if cfg.gemini_api_key else "未配置 Gemini API 密钥")
        result = dict(backend=cfg.image_backend, base_url=cfg.image_base_url)
        try:
            return self._probe_models(self._image_adapter(cfg, probe=True), result, saved, cfg)
        except Exception as exc:
            return self._probe_error(exc, result, saved, cfg)

    @staticmethod
    def _probe_models(client, result, saved, cfg):
        try:
            models = client.list_models()
        finally:
            client.close()
        return dict(result, ok=True, models=[saved.redact(cfg.redact(m)) for m in models[:300]],
                    count=len(models), error=None)

    @staticmethod
    def _probe_error(exc, result, saved, cfg):
        return dict(result, ok=False, models=[], count=0,
                    error=saved.redact(cfg.redact(str(exc) or type(exc).__name__)))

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

    @staticmethod
    def _check_links(root):
        if root.is_symlink() or root.is_junction():
            raise ValueError("项目目录含链接，已拒绝执行")
        for path in root.rglob("*"):
            if path.is_symlink() or path.is_junction():
                raise ValueError("项目目录含链接，已拒绝执行")

    def _pack_inputs(self, root):
        self.idle()
        self._check_links(root)
        source, plan = root / "source.png", root / "plan.json"
        if not source.is_file() or not plan.is_file():
            raise ValueError("请先上传原画并生成规划")
        return source, SplitPlan.model_validate_json(plan.read_bytes())

    @staticmethod
    def _url(root, rel):
        version = local_file(root, rel).stat().st_mtime_ns
        return f"/api/projects/{root.name}/files/{quote(rel)}?v={version}"

    def export_pack(self, root, layer_ids=None) -> dict:
        with self.lock:
            source, plan = self._pack_inputs(root)
            if layer_ids is not None and (not isinstance(layer_ids, list)
                                          or not all(isinstance(i, str) for i in layer_ids)):
                raise ValueError("图层列表无效")
            data = export_prompt_pack(source, plan, root, layer_ids=layer_ids)
            return dict(data, zip_url=self._url(root, data["zip_path"]))

    @staticmethod
    def _grid_links(pack, url):
        pack["zip_url"] = url(pack["zip_path"])
        pack["ref_urls"] = {key: url("grid_pack/" + rel) for key, rel in pack["references"].items()}
        return pack

    def export_grid(self, root, *, preset="core_face", layer_ids=None) -> dict:
        with self.lock:
            source, plan = self._pack_inputs(root)
            options = Options(grid_preset=preset, layer_ids=layer_ids)
            pack = grid_pack.export_grid_pack(source, plan, root, preset=options.grid_preset,
                                              layer_ids=options.layer_ids)
            return self._grid_links(pack, lambda rel: self._url(root, rel))

    def import_grid(self, root, image_bytes, *, sheet_id=None, filename=None, preset="core_face",
                    matte_mode="auto") -> dict:
        with self.lock:
            source, plan = self._pack_inputs(root)
            if (any(v is not None and not isinstance(v, str) for v in (sheet_id, filename))
                    or not isinstance(matte_mode, str)):
                raise ValueError("拼盘参数无效")
            return grid_pack.import_grid_sheet_image(
                image_bytes, source, plan, root, sheet_id=sheet_id, filename=filename,
                preset=Options(grid_preset=preset).grid_preset, matte_mode=matte_mode)

    def unpack_seethrough(self, root, psd_bytes) -> dict:
        with self.lock:
            self.idle()
            self._check_links(root)
            source, path = root / "source.png", root / "plan.json"
            if not source.is_file() or not psd_bytes.startswith(b"8BPS"):
                raise ValueError("请先上传原画并选择有效的 PSD")
            plan = SplitPlan.model_validate_json(path.read_bytes()) if path.is_file() else None
            with staging_directory(root) as stage:
                psd = stage / "base.psd"
                psd.write_bytes(psd_bytes)
                try:
                    report = seethrough_adapter.unpack_seethrough_psd(psd, source, root, plan=plan)
                except (EOFError, RuntimeError, OSError) as exc:
                    if isinstance(exc, OSError) and exc.errno is not None:
                        raise
                    raise ValueError("无法解包此 PSD") from exc
            return dict(report.model_dump(), layer_count=len(report.generated_layers))

    def import_layer(self, root, image_bytes, *, part_id=None, filename=None,
                     matte_mode="auto", placement="auto") -> dict:
        with self.lock:
            source, plan = self._pack_inputs(root)
            if any(v is not None and not isinstance(v, str) for v in (part_id, filename)):
                raise ValueError("图层 ID 或文件名无效")
            data = import_layer_image(image_bytes, source, plan, root, part_id=part_id,
                                      filename=filename, matte_mode=matte_mode, placement=placement)
            path = root / "split_report.json"
            report = json.loads(path.read_bytes())
            if report.get("backend") == "seethrough":
                report["backend"] = "manual"
                write_json(path, report)
            url = self._url(root, data["layer_path"])
            return dict(data, url=url, thumbnail_url=url + "&thumb=1")

    def import_nine_view(self, root, image_bytes, *, view_key="auto", filename=None) -> dict:
        with self.lock:
            source, plan = self._pack_inputs(root)
            if any(v is not None and not isinstance(v, str) for v in (view_key, filename)):
                raise ValueError("方向和文件名必须为字符串")
            data = import_nine_view_image(image_bytes, source, plan, root, view_key=view_key, filename=filename)
            return dict(data, sheet_url=self._url(root, data["sheet_path"]),
                        saved_url=self._url(root, data["saved_path"]))

    def package_vts(self, root, *, mode="face", model_name=None, pack_zip=True) -> dict:
        with self.lock:
            self.idle()
            self._check_links(root)
            if mode not in ("face", "mouse") or not isinstance(pack_zip, bool):
                raise ValueError("打包参数无效")
            if model_name is not None:
                validate_model_name(model_name)
                if self.config.redact(model_name) != model_name:
                    raise ValueError("模型名称无效")
            directory = root / "exports" / "moc3"
            entries = [f for f in directory.rglob("*.model3.json") if f.is_file()]
            if len(entries) != 1:
                raise ValueError("尚未导出 moc3 模型")
            ref = qa_reference(root, root / "model.psd")
            rig = root / "rig_report.json"
            data = json.loads(rig.read_bytes()) if rig.is_file() else {}
            regions = data.get("regions") if isinstance(data, dict) else None
            face = regions.get("face") if isinstance(regions, dict) else None
            report = package_vts_bundle_atomic_replace(
                entries[0].parent, root / "exports" / "vts", model_name=model_name or root.name,
                mode=mode, reference_image=ref, face_box=resolve_face_box(ref, face),
                bleed_textures=True, pack_zip=pack_zip)
            return self._public_vts(root, report)

    def _messages(self, items):
        return [self.config.redact(msg) if not re.search(r"[:/\\]|sk-|Bearer ", msg, re.I)
                else "详见本地诊断报告" for msg in items if isinstance(msg, str)]

    def _numbers(self, data):
        return {k: v for k, v in data.items() if re.fullmatch("[a-z][a-z0-9_]*", k)
                and self.config.redact(k) == k and type(v) in (int, float) and math.isfinite(v)}

    def _public_vts(self, root, report):
        name, mode = report["model_name"], report["mode"]
        validate_model_name(name)
        if mode not in ("face", "mouse") or self.config.redact(name) != name:
            raise ValueError("打包报告无效")

        def url(member):
            rel = "exports/vts/" + member
            if local_file(root, rel).is_file():
                return self._url(root, rel)
            return None

        textures = {}
        for member, stats in report["textures"].items():
            try:
                local_file(root, f"exports/vts/{name}/{member}")
            except ValueError:
                continue
            if self.config.redact(member) == member:
                textures[member] = {key: self._numbers(stats[key]) for key in ("before", "after")}
        return dict(model_name=name, mode=mode, counts=self._numbers(report["counts"]), textures=textures,
                    warnings=self._messages(report["warnings"]), artifact_errors=self._messages(report["artifact_errors"]),
                    zip_crc_ok=report.get("zip_crc_ok") if type(report.get("zip_crc_ok")) is bool else None,
                    file_count=len(report["files"]), zip_url=url(f"{name}_VTS_share.zip"),
                    icon_url=url(f"{name}/icon.png"), vtube_url=url(f"{name}/{name}.vtube.json"),
                    preset_urls={key: url(f"_presets/{name}.{key}.vtube.json") for key in ("face", "mouse")})

    def _moc_info(self, root, files):
        members = sorted(rel for rel in files if rel.startswith("exports/moc3/"))
        moc = next((rel for rel in members if rel.lower().endswith(".moc3")), None)
        if not moc:
            return None
        info = parse_moc3(local_file(root, moc))
        result = {k: info[k] for k in ("version", "endian", "is_placeholder", "counts", "canvas")}
        result.update(errors=self._messages(info["errors"]), warnings=self._messages(info["warnings"]),
                      texture_bleed=None)
        for rel in members:
            if rel.lower().endswith(".model3.json"):
                refs = json.loads(local_file(root, rel).read_bytes())["FileReferences"]
                parent = rel.rsplit("/", 1)[0]
                if refs.get("Textures") and parent + "/" + refs["Moc"] == moc:
                    texture = local_file(root, parent + "/" + refs["Textures"][0])
                    if texture.is_file():
                        result["texture_bleed"] = inspect_texture_bleed(texture, rim_radius=4)
                    break
        return result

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
        # Optional diagnostics must not break the project view on incomplete exports.
        invalid = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError,
                   Image.DecompressionBombError)
        try:
            result["moc3_info"] = self._moc_info(root, files)
        except invalid:
            result["moc3_info"] = None
        try:
            report = local_file(root, "exports/vts/_vts_build_report.json")
            result["vts_package"] = self._public_vts(root, json.loads(report.read_bytes())) if report.is_file() else None
        except invalid:
            result["vts_package"] = None
        result["psd"] = {k: files.get(k + ".psd") for k in ("input", "model")}
        if "source.png" in files:
            with Image.open(root / "source.png") as image:
                result["source"] = dict(files["source.png"], width=image.width, height=image.height)
        for key in ("plan", "manifest", "split_report", "postprocess_report", "rig_report", "qa_report"):
            file = key + ".json"
            result[key] = json.loads((root / file).read_bytes()) if file in files else None
        pack_file = "prompt_pack/prompt_pack.json"
        if pack_file in files:
            pack = json.loads((root / pack_file).read_bytes())
            pack["zip_url"] = files.get("prompt_pack/prompt_pack.zip", {}).get("url")
            pack["ref_urls"] = {k: files.get("prompt_pack/" + v, {}).get("url")
                                for k, v in pack["references"].items()}
            result["prompt_pack"] = pack
        failed = (result["split_report"] or {}).get("failed_layers", {})
        result["layers"] = []
        parts = (result["plan"] or {}).get("layers_front_to_back", [])
        backend = (result["split_report"] or {}).get("backend")
        external = not result["plan"] and backend == "seethrough"
        if "seethrough_manifest.json" in files:
            base = json.loads((root / "seethrough_manifest.json").read_bytes())
            result["seethrough_base"] = dict(layer_count=len(base["layers"]), hybrid=backend == "hybrid")
        grid_file = "grid_pack/grid_pack.json"
        if grid_file in files:
            grid = json.loads((root / grid_file).read_bytes())
            result["grid_pack"] = self._grid_links(grid, lambda rel: files.get(rel, {}).get("url"))
            for sheet in grid["sheets"]:
                ready = sum(f"layers/{cell['id']}.png" in files for cell in sheet["cells"])
                sheet.update(ready_count=ready, total_cells=len(sheet["cells"]),
                             ref_url=grid["ref_urls"].get(sheet["ref_key"]))
        prompts = {}
        source = result["source"]
        if result["plan"] and source:
            plan = SplitPlan.model_validate(result["plan"])
            entries = build_nine_view_entries(plan, source["width"], source["height"])
            ref_url = files.get("prompt_pack/refs/head_crop.png", {}).get("url")
            for entry in entries:
                url = files.get(f"nine_view/{entry['key']}.png", {}).get("url")
                entry.update(status="ready" if url else "pending", url=url, ref_url=ref_url)
            result["nine_view_prompts"] = entries
        if external:
            parts = (result["manifest"] or {}).get("layers", [])
        elif parts and source:
            entries = build_prompt_entries(
                plan, source["width"], source["height"],
                rear_hair_ref_available="prompt_pack/refs/rear_hair_ref.png" in files)
            for entry in entries:
                meta = {k: entry[k] for k in ("crop_source", "blend_mode", "prompt_chroma", "notes", "ref_key")}
                meta["ref_url"] = files.get(f"prompt_pack/refs/{entry['ref_key']}.png", {}).get("url")
                prompts[entry["id"]] = meta
        for part in parts:
            key = part["id"]
            rel = part["image_path"] if external else f"layers/{key}.png"
            url = files.get(rel, {}).get("url")
            status = "failed" if key in failed else "ready" if url else "pending"
            result["layers"].append(dict(id=key, name=part["name"], status=status,
                                         url=url, thumbnail_url=url + "&thumb=1" if url else None,
                                         error=failed.get(key), **prompts.get(key, {})))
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
            if cfg.redact(opts.intent) != opts.intent:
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
            self._check_links(root)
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

    def discover_psd2live(self) -> dict:
        endpoint, token = psd2live_mcp.discover_local_psd2live_mcp()
        with self.lock:
            if not token:
                return dict(found=False, config=self.config.public(), probe=None,
                            error="未检测到本机 PSD2Live MCP 令牌，请先打开 PSD2Live 并在设置中开启 MCP")
            updates = {"psd2live_token": token}
            if endpoint:
                updates["psd2live_endpoint"] = endpoint
            config = self._candidate(updates)
            if endpoint:
                write_json(self._settings_path(), config.model_dump())
            self.config = config
        return dict(found=True, config=config.public(), probe=self.probe_psd2live(), error=None)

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
                update("gemini", 8, "请求模型结构化分析")
            else:
                operation = args[0] if method == "call" and args else method
                update("qa" if action == "qa" else "rig", 78, f"PSD2Live · {operation}")

        def gemini():
            if self.gemini_factory:
                adapter = self.gemini_factory(cfg)
            else:
                if not cfg.gemini_api_key:
                    raise ValueError("请在设置中填写 Gemini API 密钥")
                adapter = GoogleGenAIAdapter(api_key=cfg.gemini_api_key, vertexai=cfg.gemini_vertexai)
            if hasattr(adapter, "close"):
                stack.callback(adapter.close)
            return SessionClient(adapter, cfg, activity)

        def image_client():
            if cfg.image_backend == "gemini":
                return gemini()
            adapter = self._image_adapter(cfg)
            stack.callback(adapter.close)
            return SessionClient(adapter, cfg, activity)

        effective_image_model = cfg.gemini_image_model if cfg.image_backend == "gemini" else cfg.image_model
        compat = cfg.planner_backend == "openai_compat"
        effective_planner_model = cfg.planner_model if compat else cfg.gemini_planner_model

        def planner():
            if not compat:
                return gemini()
            adapter = self.planner_factory(cfg) if self.planner_factory else OpenAICompatPlannerAdapter(
                cfg.planner_base_url, cfg.planner_api_key)
            stack.callback(adapter.close)
            return SessionClient(adapter, cfg, activity)

        def optional(name):
            path = root / name
            return path if path.is_file() else None

        if action in ("plan", "split", "run") and not source.is_file():
            raise ValueError("请先上传原画")
        planning = dict(mode=opt.mode, intent=opt.intent, planner_model=effective_planner_model)
        if action == "plan" or (action == "split" and not plan_path.exists() and opt.mode == "preset"):
            plan = plan_with_gemini(planner() if opt.mode == "dynamic" else None, source, **planning)
            save_plan(root, plan)
            if action == "plan":
                return {"layers": len(plan.layers_front_to_back)}
        images = dict(nine_view=opt.nine_view, native_alpha=opt.native_alpha,
                      image_model=effective_image_model)
        if action == "split":
            plan = SplitPlan.model_validate_json(plan_path.read_bytes())
            total = len(opt.layer_ids or plan.layers_front_to_back)
            client = image_client() if opt.backend != "seethrough" or opt.nine_view else None
            if opt.backend == "nb3-grid":
                images.update(grid_preset=opt.grid_preset)
            elif opt.backend == "seethrough":
                images.update(seethrough_head_pass=opt.seethrough_head_pass,
                              seethrough_python=cfg.seethrough_python or None,
                              seethrough_repo=cfg.seethrough_repo or None)
            split = pipeline.run_split_stage(client, source, plan, root, backend=opt.backend,
                                             layer_ids=opt.layer_ids, force=opt.force, **images)
            # NB3 writes a fine-only manifest even for a single redraw.
            if opt.backend == "nb3" and opt.layer_ids and (root / "seethrough_manifest.json").is_file():
                with Image.open(source) as image:
                    seethrough_adapter._write_fine_manifest(
                        root, plan, source, *image.size, seethrough_adapter._fine_files(root, plan))
                split.backend = "hybrid"
                write_json(root / "split_report.json", split.model_dump())
            if split.failed_layers:
                raise RuntimeError(f"拆件失败 · {split.failed_layers}")
            return dict(generated=len(split.generated_layers), cached=len(split.skipped_cached_layers))

        refine = dict(enable_edge_refine=opt.enable_edge_refine, enable_face_clean=opt.enable_face_clean,
                      build_psd=opt.build_psd, max_shift=opt.max_shift,
                      canvas_margin=opt.canvas_margin, rebuild_source=opt.rebuild_source)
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
        qa_cfg = qa_config(opt, effective_planner_model)
        refs = dict(postprocess_report_path=optional("postprocess_report.json"),
                    nine_view_sheet_path=optional("nine_view/nine_view_sheet.png"))
        if action == "qa":
            rig_path = optional("rig_report.json")
            rig_data = json.loads(rig_path.read_bytes()) if rig_path else {}
            psd = root / PureWindowsPath(rig_data.get("psd_path") or "model.psd").name
            refs["reference_image_path"] = qa_reference(root, psd)
            report = pipeline.run_qa_stage(root, config=qa_cfg, rig_report_path=rig_path,
                                           mcp_client=mcp, gemini_client=planner() if opt.use_visual_review else None,
                                           **refs)
            if not report.passed:
                raise RuntimeError(report.summary)
            return dict(passed=True, rounds=report.rounds_executed)
        rig_cfg = RigConfig(modifiers=opt.modifiers, simulation_presets=opt.simulation_presets,
                            export_targets=opt.rig_targets if action == "run" else opt.export_targets,
                            back_hair_mode=opt.back_hair_mode, render_face_closeup=opt.render_face_closeup,
                            mouth_outline=opt.mouth_outline, head_strength=opt.head_strength,
                            body_strength=opt.body_strength,
                            render_poses=opt.render_poses, save_project=opt.save_project)
        vts = dict(package_vts=opt.vts_package, vts_mode=opt.vts_mode, vts_pack_zip=opt.vts_package)
        if action == "rig":
            psd = (optional("model.psd") or optional("input.psd")) if opt.psd_source == "auto" else optional(
                opt.psd_source + ".psd")
            if not psd:
                raise ValueError("请先精修生成或上传 PSD")
            refs["reference_image_path"] = qa_reference(root, psd)
            report = pipeline.run_rig_stage(psd, root, config=rig_cfg, client=mcp, qa=opt.qa,
                                            qa_config=qa_cfg, **vts, **refs,
                                            qa_client=planner() if opt.qa and opt.use_visual_review else None)
            if any(item.errors for item in report.exports):
                raise RuntimeError("部分导出失败，请查看建模报告")
            return dict(exports=len(report.exports), state=report.final_state)
        if compat or cfg.image_backend != "gemini":
            if opt.mode == "dynamic":
                planning["planner_client"] = planner()
            if opt.qa and opt.use_visual_review:
                planning["qa_client"] = planner()
        report = pipeline.run_end_to_end_pipeline(
            source, root, client=image_client(), apose=opt.apose, rig=opt.rig, rig_config=rig_cfg,
            rig_client=mcp, qa=opt.qa, qa_config=qa_cfg, **vts, **planning, **images, **refine)
        return report.model_dump(include={"mae_before", "mae_after"})
