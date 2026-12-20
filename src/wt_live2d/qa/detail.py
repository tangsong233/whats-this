"""Measure local fidelity and pose response on already rendered pixels."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def _box(rect, source_size, target_size):
    if len(rect) != 4 or not (0 <= rect[0] < rect[2] <= source_size[0]
                               and 0 <= rect[1] < rect[3] <= source_size[1]):
        raise ValueError("Invalid reference region")
    return tuple(round(v * target_size[i % 2] / source_size[i % 2]) for i, v in enumerate(rect))


def _white(image):
    return Image.alpha_composite(Image.new("RGBA", image.size, "white"), image.convert("RGBA")).convert("RGB")


def bilateral_ratio(metrics):
    changes = {m.pose_name: m.region_change.get("face") for m in metrics}
    left, right = changes.get("angle_x_left"), changes.get("angle_x_right")
    if left is None or right is None:
        return None
    return max(left, right) / max(min(left, right), 1e-3)


def _load_closeups(paths, viewport, count, source, regions):
    """Use a complete, consistently sized pose set or fall back to the full frames."""
    if (not paths or len(paths) != count or not isinstance(viewport, (tuple, list))
            or len(viewport) != 4 or any(type(v) is not int for v in viewport)):
        return None
    x, y, w, h = viewport
    if not (0 <= x < x+w <= source.width and 0 <= y < y+h <= source.height):
        return None
    local = {}
    for key in ("face", "eye", "mouth"):
        left, top, right, bottom = regions[key]
        if not (x <= left < right <= x+w and y <= top < bottom <= y+h):
            return None
        local[key] = (left-x, top-y, right-x, bottom-y)
    frames = []
    try:
        for path in paths:
            with Image.open(path) as im:
                if frames and im.size != frames[0].size:
                    return None
                frames.append(_white(im))
    except (OSError, ValueError):
        return None
    return frames, source.crop((x, y, x+w, y+h)), local


def inspect_details(metrics, regions, reference_path, destination,
                    max_bilateral_asymmetry_ratio: float | None = None,
                    closeup_paths: list[str] | None = None,
                    closeup_viewport: tuple[int, int, int, int] | list[int] | None = None):
    """Use equal coordinate windows; never re-register or recolour the rendered face."""
    if not regions:
        return
    names = {m.pose_name: m for m in metrics}
    if not metrics:
        return
    if "neutral" not in names:
        metrics[0].failures.append("Missing neutral pose")
        metrics[0].passed = False
        return
    neutral = names["neutral"]
    if not reference_path or not {"face", "eye", "mouth"} <= regions.keys():
        neutral.failures.append("Missing source or feature regions")
        neutral.passed = False
        return
    if any(not m.width or not m.height for m in metrics):
        return
    with Image.open(reference_path) as im:
        source = _white(im)
    closeups = _load_closeups(closeup_paths, closeup_viewport, len(metrics), source, regions)
    if closeups:
        frames, source, regions = closeups
        base = frames[metrics.index(neutral)]
    else:
        with Image.open(neutral.image_path) as im:
            base = _white(im)
    resized = source.resize(base.size, Image.Resampling.LANCZOS)
    windows = {k: _box(v, source.size, base.size) for k, v in regions.items()}

    def distance(a, b, key):
        box = windows[key]
        if box[2]-box[0] < 4 or box[3]-box[1] < 3:
            raise ValueError("Feature crop too small to evaluate")
        return float(np.abs(np.asarray(a.crop(box), dtype=np.float32) - np.asarray(b.crop(box))).mean())

    for key in ("face", "eye", "mouth"):
        error = distance(base, resized, key)
        neutral.region_mae[key] = error
        if error > {"face": 12, "eye": 18, "mouth": 16}[key]:
            neutral.failures.append(f"Neutral {key} drift: {error:.2f}")
    neutral.passed = not neutral.failures
    x, y, right, bottom = windows["face"]
    pad = max(6, (right-x)//3)
    face = max(x-pad, 0), max(0, y-pad//2), min(base.width, right+pad), min(base.height, bottom+pad//2)
    tile = 320
    sheet = Image.new("RGB", (tile*3, (tile+28)*((len(metrics)+2)//3)), "#222831")
    draw = ImageDraw.Draw(sheet)
    for i, m in enumerate(metrics):
        if closeups:
            image = frames[i]
        else:
            with Image.open(m.image_path) as im:
                image = _white(im).resize(base.size, Image.Resampling.LANCZOS)
        for key in ("face", "eye", "mouth"):
            m.region_change[key] = distance(image, base, key)
        key = {"blink": "eye", "smile_open": "mouth"}.get(m.pose_name, "face")
        if m.pose_name in ("blink", "smile_open", "angle_x_left", "angle_x_right",
                           "angle_y_up", "angle_y_down", "angle_z_tilt") and m.region_change[key] < 2:
            m.failures.append(f"Insufficient {key} motion")
        m.passed = not m.failures
        thumb = ImageOps.contain(image if closeups else image.crop(face), (tile-4, tile-4), Image.Resampling.LANCZOS)
        left, top = (i % 3)*tile, (i//3)*(tile+28)
        sheet.paste(thumb, (left+(tile-thumb.width)//2, top+(tile-thumb.height)//2))
        draw.text((left+8, top+tile), m.pose_name, fill="#b8ead4" if m.passed else "#ff9696")
    ratio = bilateral_ratio(metrics)
    if (max_bilateral_asymmetry_ratio is not None and ratio is not None
            and ratio > max_bilateral_asymmetry_ratio):
        left, right = names["angle_x_left"], names["angle_x_right"]
        lv, rv = left.region_change["face"], right.region_change["face"]
        weaker = left if lv < rv else right
        weaker.failures.append(f"bilateral_asymmetry: left={lv:.2f} right={rv:.2f} ratio={ratio:.2f}")
        weaker.passed = False
    sheet.save(Path(destination))
