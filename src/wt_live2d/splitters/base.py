"""Preset mapping adapted from sayaka-aiart/Live2D-Parts-Splitter (MIT)."""
import json
import time
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from ..schema.split import PlannedPart, SplitPlan, SplitRunReport


class SplitterBackend(Protocol):
    def __call__(self, image_path, plan: SplitPlan, work_dir, **options) -> SplitRunReport: ...


def load_mit_presets():
    path = Path(__file__).with_name("prompts") / "mit_live2d_presets.json"
    return json.loads(path.read_bytes())


def preset_part(record):
    n = int(record["id"][:3])
    if n <= 2:
        group, role = "Head/Accessories", "accessory"
    elif n <= 8:
        group, role = "Head/Hair", "hair_front"
    elif n <= 24:
        group, role = "Head/Eyes", "eye"
    elif 26 <= n <= 31:
        group, role = "Head/Mouth", "mouth"
    elif n <= 37:
        group, role = "Head/Face", "face" if n == 33 else "other"
    elif n <= 56:
        group, role = "Body", "body"
    else:
        group, role = "Back", "hair_back" if n == 57 else "accessory"
    role = {"multiply": "shadow", "linear_dodge": "highlight"}.get(record["blend_mode"], role)
    return PlannedPart(**record, group=group, role=role)


def write_json(path, value, *, retries=5, delay_seconds=0.02):
    if retries < 0 or delay_seconds < 0:
        raise ValueError("retries and delay_seconds must be nonnegative")
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    temp = path.with_name(f".{uuid4().hex}.tmp")
    try:
        temp.write_text(data + "\n", encoding="utf-8", newline="\n")
        for attempt in range(retries + 1):
            try:
                temp.replace(path)
                break
            except PermissionError:
                if attempt == retries:
                    raise
                time.sleep(delay_seconds * 2**attempt)
    finally:
        temp.unlink(missing_ok=True)
