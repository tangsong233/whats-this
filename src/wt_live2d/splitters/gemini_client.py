import base64
import json
import math
import os
import re
import time
from collections.abc import Sequence
from typing import Protocol
from urllib.parse import urlsplit

import httpx
from google import genai

ImageInput = bytes | bytearray | Sequence[bytes]


class GeminiGenerationError(RuntimeError):
    pass


class FatalGenerationError(GeminiGenerationError):
    pass


class GeminiClientProtocol(Protocol):
    def plan_json(self, model, prompt, image_png_bytes: ImageInput, schema_model): ...

    def generate_image(self, model, prompt, reference_images_png_bytes, *,
                       aspect_ratio="1:1", image_size="2K", transparent=True,
                       thinking_level="medium") -> bytes: ...


def _block(data):
    return {"type": "image", "mime_type": "image/png",
            "data": base64.b64encode(data).decode("ascii")}


def _get(obj, field):
    return obj.get(field) if isinstance(obj, dict) else getattr(obj, field, None)


def _image_bytes(result):
    data = _get(_get(result, "output_image"), "data")
    if not data:
        for step in _get(result, "steps") or []:
            if _get(step, "type") == "model_output":
                for block in _get(step, "content") or []:
                    if _get(block, "type") == "image" and _get(block, "data"):
                        data = _get(block, "data")
    if not data:
        raise GeminiGenerationError("Gemini returned no image")
    return base64.b64decode(data, validate=True)


class GoogleGenAIAdapter:
    supports_native_alpha = True

    def __init__(self, api_key=None, *, vertexai=None, max_retries=2, backoff_seconds=1.0):
        key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if not key:
            raise ValueError("Set GEMINI_API_KEY before calling Gemini")
        if max_retries < 0 or backoff_seconds < 0:
            raise ValueError("retry count and delay must be non-negative")
        if vertexai is None:
            vertexai = os.getenv("GEMINI_VERTEXAI", "").strip().lower() in ("1", "true", "yes")
        options = {"vertexai": True} if vertexai else {}
        self.client = genai.Client(api_key=key, **options, http_options={
            "api_version": "v1beta1" if vertexai else "v1beta", "timeout": 300_000,
        })
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

    def close(self):
        close = getattr(self.client, "close", None)
        if close:
            close()

    def _request(self, decode, **payload):
        for attempt in range(self.max_retries + 1):
            try:
                result = self.client.interactions.create(**payload)
                status = _get(result, "status")
                if status in ("failed", "cancelled", "incomplete"):
                    raise GeminiGenerationError(f"Gemini interaction {status}")
                return decode(result)
            except Exception as exc:
                if attempt == self.max_retries:
                    if isinstance(exc, GeminiGenerationError):
                        raise
                    raise GeminiGenerationError(
                        f"Gemini request or decoding failed ({type(exc).__name__})"
                    ) from exc
                time.sleep(self.backoff_seconds * 2**attempt)

    def plan_json(self, model, prompt, image_png_bytes: ImageInput, schema_model):
        images = [image_png_bytes] if isinstance(image_png_bytes, (bytes, bytearray)) else image_png_bytes
        if not images:
            raise ValueError("expected at least one image")
        blocks = [_block(image) for image in images]
        return self._request(
            lambda result: schema_model.model_validate_json(result.output_text),
            model=model, input=[*blocks, {"type": "text", "text": prompt}],
            response_format={"type": "text", "mime_type": "application/json",
                             "schema": schema_model.model_json_schema()},
        )

    def generate_image(self, model, prompt, reference_images_png_bytes, *,
                       aspect_ratio="1:1", image_size="2K", transparent=True,
                       thinking_level="medium"):
        if thinking_level not in ("minimal", "medium", "high"):
            raise ValueError("thinking_level must be minimal, medium or high")
        blocks = [_block(image) for image in reference_images_png_bytes]
        return self._request(
            _image_bytes, model=model, input=[*blocks, {"type": "text", "text": prompt}],
            response_modalities=["text", "image"],
            generation_config={"thinking_level": thinking_level},
            response_format={"type": "image",
                             "background": "transparent" if transparent else "opaque",
                             "mime_type": "image/png", "aspect_ratio": aspect_ratio,
                             "image_size": image_size},
        )


def _gateway_root(url):
    if not url or re.search(r"[\s\\?#\x00-\x1f]", url):
        raise ValueError("Invalid planner base_url")
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port
        normalized = httpx.URL(url)
    except (ValueError, httpx.InvalidURL):
        raise ValueError("Invalid planner base_url") from None
    if (parts.scheme not in ("http", "https") or not host or parts.username is not None
            or port == 0 or parts.netloc.endswith(":") or not normalized.host):
        raise ValueError("Invalid planner base_url")
    if parts.scheme == "http" and not re.fullmatch(
            r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?", parts.netloc.lower()):
        raise ValueError("Planner requires HTTPS outside loopback")
    return url.rstrip("/")


def _parse_content(result, schema):
    content = result["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(block.get("text", "") for block in content if isinstance(block, dict))
    if not isinstance(content, str):
        raise ValueError("Missing response text")
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.I).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start or text.startswith("["):
        raise ValueError("Expected one JSON object")
    return schema.model_validate_json(text[start:end + 1])


def _model_ids(result):
    if not isinstance(result["data"], list):
        raise ValueError("Invalid models response")
    return [entry["id"] for entry in result["data"]
            if isinstance(entry, dict) and isinstance(entry.get("id"), str)]


class OpenAICompatPlannerAdapter:
    def __init__(self, base_url, api_key=None, *, max_retries=2, backoff_seconds=1.0,
                 timeout_seconds=120.0, http_client=None):
        self.root = _gateway_root(base_url)
        if max_retries < 0 or backoff_seconds < 0:
            raise ValueError("retry count and delay must be non-negative")
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._owned = http_client is None
        self.client = httpx.Client(timeout=timeout_seconds) if self._owned else http_client

    def close(self):
        if self._owned:
            self.client.close()

    def _request(self, path, decode, payload=None):
        for attempt in range(self.max_retries + 1):
            try:
                url = self.root + path
                if payload is None:
                    response = self.client.get(url, headers=self._headers)
                else:
                    response = self.client.post(url, headers=self._headers, json=payload)
                    if (response.status_code == 400 and "response_format" in payload
                            and "response_format" in response.text.lower()):
                        del payload["response_format"]
                        response = self.client.post(url, headers=self._headers, json=payload)
            except (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError,
                    httpx.DecodingError):
                reason = "network error"
            except (httpx.HTTPError, ValueError):
                raise GeminiGenerationError("Planner request failed") from None
            else:
                status = response.status_code
                if response.is_success:
                    try:
                        return decode(response.json())
                    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
                        reason = "invalid response"
                elif status == 429 or 500 <= status < 600:
                    reason = f"HTTP {status}"
                else:
                    raise GeminiGenerationError(f"Planner HTTP {status}")
            if attempt == self.max_retries:
                raise GeminiGenerationError(f"Planner failed: {reason}")
            time.sleep(self.backoff_seconds * 2**attempt)

    def list_models(self) -> list[str]:
        return self._request("/models", _model_ids)

    def plan_json(self, model, prompt, image_png_bytes: ImageInput, schema_model):
        images = [image_png_bytes] if isinstance(image_png_bytes, (bytes, bytearray)) else image_png_bytes
        if not images:
            raise ValueError("expected at least one image")
        blocks = [{"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + _block(image)["data"]}} for image in images]
        system = ("Return exactly one JSON object strictly matching this JSON Schema. "
                  "No explanations, markdown or extra keys.\n" + json.dumps(schema_model.model_json_schema()))
        payload = dict(model=model, temperature=0, max_tokens=8192, response_format={"type": "json_object"},
                       messages=[{"role": "system", "content": system},
                                 {"role": "user", "content": [*blocks, {"type": "text", "text": prompt}]}])
        return self._request("/chat/completions", lambda data: _parse_content(data, schema_model), payload)

    def generate_image(self, *args, **kwargs):
        raise NotImplementedError("OpenAI-compatible planner backend does not support image generation")


class CompositeGeminiClient:
    def __init__(self, planner_client, image_client=None):
        self.planner_client = planner_client
        self.image_client = image_client

    @property
    def supports_native_alpha(self) -> bool:
        return bool(getattr(self.image_client, "supports_native_alpha", True))

    def plan_json(self, *args, **kwargs):
        if self.planner_client is None:
            raise ValueError("Missing planner client")
        return self.planner_client.plan_json(*args, **kwargs)

    def generate_image(self, *args, **kwargs):
        if self.image_client is None:
            raise ValueError("Missing image client")
        return self.image_client.generate_image(*args, **kwargs)

    def close(self):
        try:
            _close(self.planner_client)
        finally:
            if self.image_client is not self.planner_client:
                _close(self.image_client)


def _close(client):
    close = getattr(client, "close", None)
    if close:
        close()


def planner_model_from_env(default):
    return os.getenv("WT_PLANNER_MODEL") or os.getenv("GEMINI_PLANNER_MODEL") or default


def planner_backend():
    backend = os.getenv("WT_PLANNER_BACKEND", "gemini").strip().lower()
    if backend not in ("gemini", "openai_compat"):
        raise ValueError("Invalid WT_PLANNER_BACKEND")
    return backend


def build_planner_client_from_env():
    if planner_backend() == "gemini":
        return GoogleGenAIAdapter()
    return OpenAICompatPlannerAdapter(os.getenv("WT_PLANNER_BASE_URL"), os.getenv("WT_PLANNER_API_KEY"))


def _aspect_to_openai_size(aspect_ratio: str) -> str:
    if re.fullmatch(r"[1-9][0-9]*x[1-9][0-9]*", aspect_ratio):
        return aspect_ratio
    if aspect_ratio in ("3:2", "4:3", "5:4"):
        return "1536x1024"
    if aspect_ratio in ("2:3", "3:4", "4:5"):
        return "1024x1536"
    if aspect_ratio in ("16:9", "2:1", "21:9", "4:1", "8:1"):
        return "1792x1024"
    if aspect_ratio in ("9:16", "1:2", "1:4", "1:8"):
        return "1024x1792"
    return "1024x1024"


class _Cooldown:
    def __init__(self, interval, clock, sleeper):
        self.interval = float(interval)
        if not math.isfinite(self.interval) or not 0 <= self.interval <= 300:
            raise ValueError("Image cooldown must be between 0 and 300 seconds")
        self.clock = clock
        self.sleep = sleeper
        self.last = None

    def wait(self):
        now = self.clock()
        if self.last is not None:
            remaining = self.interval - (now - self.last)
            if remaining > 0:
                self.sleep(remaining)
                now = self.clock()
        self.last = now


def _decode_b64(data):
    if isinstance(data, str) and data:
        try:
            return base64.b64decode(data, validate=True)
        except ValueError:
            pass
    raise GeminiGenerationError("Invalid base64 image")


class _ImageGateway:
    supports_native_alpha = False

    def __init__(self, base_url, api_key=None, *, min_interval_seconds=15.0,
                 timeout_seconds=300.0, http_client=None, clock=time.monotonic, sleeper=time.sleep):
        self.root = _gateway_root(base_url)
        self._fatal_status = None
        self._cooldown = _Cooldown(min_interval_seconds, clock, sleeper)
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._owned = http_client is None
        self.client = httpx.Client(timeout=timeout_seconds) if self._owned else http_client

    def close(self):
        if self._owned:
            self.client.close()

    def plan_json(self, *args, **kwargs):
        raise NotImplementedError

    def _before_generation(self):
        # A partial split may still be followed by a nine-view stage.
        if self._fatal_status is not None:
            raise FatalGenerationError(f"Image gateway HTTP {self._fatal_status}")
        self._cooldown.wait()

    def _check_status(self, status):
        if not 200 <= status < 300:
            fatal = status in (401, 403, 429) or 500 <= status < 600
            if fatal:
                self._fatal_status = status
                raise FatalGenerationError(f"Image gateway HTTP {status}")
            raise GeminiGenerationError(f"Image gateway HTTP {status}")

    def _request(self, method, url, *, fallback=None, **kwargs):
        # A generation POST may already have been billed even on timeout.
        try:
            with self.client.stream(method, url, headers=self._headers,
                                    follow_redirects=False, **kwargs) as response:
                if response.status_code != 404 or not fallback:
                    self._check_status(response.status_code)
                    response.read()
                    result = response.json()
                    if not isinstance(result, dict):
                        raise GeminiGenerationError("Invalid image gateway response")
                    return result
            return self._request("GET", fallback)
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            raise GeminiGenerationError("Image gateway request or JSON decoding failed") from None

    def list_models(self) -> list[str]:
        try:
            return _model_ids(self._request("GET", self.root + "/models"))
        except (KeyError, ValueError):
            raise GeminiGenerationError("Invalid models response") from None


class OpenAICompatImageAdapter(_ImageGateway):
    def _download(self, url):
        limit = 32 * 1024 * 1024
        try:
            if re.search(r"[\s\\#\x00-\x1f\x7f]", url):
                raise ValueError
            _gateway_root(url.partition("?")[0])
            # Signed download URLs must never receive the gateway credentials.
            with self.client.stream("GET", url, follow_redirects=False, auth=None) as response:
                self._check_status(response.status_code)
                if int(response.headers.get("content-length", "0")) > limit:
                    raise GeminiGenerationError("Image exceeds 32 MiB")
                data = bytearray()
                for chunk in response.iter_bytes():
                    if len(data) + len(chunk) > limit:
                        raise GeminiGenerationError("Image exceeds 32 MiB")
                    data.extend(chunk)
                if data:
                    return bytes(data)
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            raise GeminiGenerationError("Invalid image URL or download failed") from None
        raise GeminiGenerationError("Empty image download")

    def generate_image(self, model, prompt, reference_images_png_bytes, *, aspect_ratio="1:1",
                       image_size="2K", transparent=False, thinking_level="medium") -> bytes:
        self._before_generation()
        fields = dict(model=model, prompt=prompt, size=_aspect_to_openai_size(aspect_ratio),
                      response_format="b64_json")
        refs = reference_images_png_bytes
        if refs:
            field = "image" if len(refs) == 1 else "image[]"
            files = [(field, (f"ref_{i}.png", data, "image/png")) for i, data in enumerate(refs)]
            result = self._request("POST", self.root + "/images/edits",
                                   data=dict(fields, n="1"), files=files)
        else:
            result = self._request("POST", self.root + "/images/generations", json=dict(fields, n=1))
        items = result.get("data")
        if isinstance(items, list) and items and isinstance(items[0], dict):
            item = items[0]
            if "b64_json" in item:
                return _decode_b64(item["b64_json"])
            if isinstance(item.get("url"), str):
                return self._download(item["url"])
        raise GeminiGenerationError("No image in OpenAI response")


class GeminiRestImageAdapter(_ImageGateway):
    def __init__(self, base_url, api_key=None, *, min_interval_seconds=15.0,
                 timeout_seconds=300.0, http_client=None, clock=time.monotonic, sleeper=time.sleep):
        super().__init__(base_url, api_key, min_interval_seconds=min_interval_seconds,
                         timeout_seconds=timeout_seconds, http_client=http_client, clock=clock, sleeper=sleeper)
        if api_key:
            self._headers["x-goog-api-key"] = api_key
        self._beta = (self.root if self.root.endswith("/v1beta")
                      else self.root.removesuffix("/v1") + "/v1beta")

    def list_models(self) -> list[str]:
        if self.root.endswith(("/v1", "/v1beta")):
            result = self._request("GET", self.root + "/models")
        else:
            result = self._request("GET", self.root + "/v1/models", fallback=self._beta + "/models")
        if isinstance(result.get("data"), list):
            names = _model_ids(result)
        elif isinstance(result.get("models"), list):
            names = [m["name"] for m in result["models"]
                     if isinstance(m, dict) and isinstance(m.get("name"), str)]
        else:
            raise GeminiGenerationError("Invalid models response")
        return [name.removeprefix("models/") for name in names]

    def generate_image(self, model, prompt, reference_images_png_bytes, *, aspect_ratio="1:1",
                       image_size="2K", transparent=False, thinking_level="medium") -> bytes:
        model = model.removeprefix("models/")
        if ".." in model or not re.fullmatch(r"[A-Za-z0-9._:-]+", model):
            raise ValueError("Invalid Gemini image model")
        self._before_generation()
        parts = [{"inlineData": {"mimeType": "image/png", "data": base64.b64encode(ref).decode("ascii")}}
                 for ref in reference_images_png_bytes]
        parts.append({"text": prompt})
        body = {"contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"responseModalities": ["IMAGE"],
                                     "imageConfig": {"aspectRatio": aspect_ratio, "imageSize": image_size}}}
        result = self._request("POST", f"{self._beta}/models/{model}:generateContent", json=body)
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            raise GeminiGenerationError("Invalid Gemini REST candidates")
        for candidate in candidates:
            content = candidate.get("content") if isinstance(candidate, dict) else None
            if not isinstance(content, dict) or not isinstance(content.get("parts"), list):
                continue
            for part in content["parts"]:
                if not isinstance(part, dict):
                    continue
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict):
                    mime = inline.get("mimeType") or inline.get("mime_type")
                    if isinstance(mime, str) and mime.startswith("image/"):
                        return _decode_b64(inline.get("data"))
        raise GeminiGenerationError("No image in Gemini REST response")


def image_backend() -> str:
    backend = os.getenv("WT_IMAGE_BACKEND", "gemini").strip().lower()
    if backend not in ("gemini", "openai_images", "gemini_rest"):
        raise ValueError("Invalid WT_IMAGE_BACKEND")
    return backend


def image_model_from_env(default: str) -> str:
    backend = image_backend()
    model = os.getenv("GEMINI_IMAGE_MODEL")
    if backend == "gemini":
        return model or default
    fallback = "nano3" if backend == "openai_images" else "gemini-3.1-flash-image"
    return os.getenv("WT_IMAGE_MODEL") or model or fallback


def build_image_client_from_env():
    backend = image_backend()
    if backend == "gemini":
        return GoogleGenAIAdapter()
    adapter = OpenAICompatImageAdapter if backend == "openai_images" else GeminiRestImageAdapter
    return adapter(os.getenv("WT_IMAGE_BASE_URL"), os.getenv("WT_IMAGE_API_KEY"),
                   min_interval_seconds=os.getenv("WT_IMAGE_COOLDOWN_SECONDS", "15"))


def build_gemini_client_from_env():
    if planner_backend() == image_backend() == "gemini":
        return GoogleGenAIAdapter()
    planner = build_planner_client_from_env()
    try:
        return CompositeGeminiClient(planner, build_image_client_from_env())
    except Exception:
        _close(planner)
        raise
