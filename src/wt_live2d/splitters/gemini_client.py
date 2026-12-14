import base64
import json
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


def build_gemini_client_from_env():
    if planner_backend() == "gemini":
        return GoogleGenAIAdapter()
    planner = build_planner_client_from_env()
    try:
        return CompositeGeminiClient(planner, GoogleGenAIAdapter())
    except Exception:
        planner.close()
        raise
