import base64
import os
import time
from collections.abc import Sequence
from typing import Protocol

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
    def __init__(self, api_key=None, *, max_retries=2, backoff_seconds=1.0):
        key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if not key:
            raise ValueError("Set GEMINI_API_KEY before calling Gemini")
        if max_retries < 0 or backoff_seconds < 0:
            raise ValueError("retry count and delay must be non-negative")
        self.client = genai.Client(api_key=key, http_options={
            "api_version": "v1beta", "timeout": 300_000,
        })
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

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
