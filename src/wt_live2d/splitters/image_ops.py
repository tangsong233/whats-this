"""Crop and matte operations adapted from sayaka-aiart/Live2D-Parts-Splitter (MIT)."""
import cv2
import numpy as np
from PIL import Image, ImageOps

from ..postprocess.edge_cleaner import green_matte
from ..schema.split import CropBox, RecommendedCrops


def compute_auto_fit_crops(image) -> RecommendedCrops:
    rgba = np.asarray(image.convert("RGBA") if isinstance(image, Image.Image) else image)
    h, w = rgba.shape[:2]
    if rgba.shape[2] == 4 and np.any(rgba[..., 3] < 16):
        mask = rgba[..., 3] >= 16
    else:
        mask = rgba[..., :3].min(axis=2) < 245
    x, y, bw, bh = cv2.boundingRect(mask.astype(np.uint8))
    if not bh:
        x, y, bw, bh = 0, 0, w, h

    def square(center, side):
        return CropBox(x_norm=(x + bw / 2) / w, y_norm=(y + center * bh) / h,
                       size_norm=max(.05, side / max(w, h)))

    def from_bottom(side):
        # Anchor the lower-body crop to the bottom of the character: the waist
        # sits well above the canvas midpoint, so a fixed centre clipped the top
        # of the skirt/shorts for long-legged characters.
        bottom = min(y + bh, h)
        center = max(side / 2, bottom - side / 2)
        return CropBox(x_norm=(x + bw / 2) / w, y_norm=center / h,
                       size_norm=max(.05, side / max(w, h)))

    return RecommendedCrops(
        face_zoom=square(.14, max(.29 * bh, .36 * bw)),
        head_crop=square(.15, max(.41 * bh, .65 * bw)),
        upper_crop=square(.30, max(.68 * bh, 1.06 * bw)),
        lower_crop=from_bottom(max(.70 * bh, 1.06 * bw)),
    )


def compute_crop_box(crop: CropBox, w: int, h: int) -> tuple[int, int, int]:
    """Centers use the corresponding axis, side uses the canvas long edge."""
    size = max(1, round(crop.size_norm * max(w, h)))
    return round(crop.x_norm * w - size / 2), round(crop.y_norm * h - size / 2), size


def _copy_region(source, dest, x, y):
    h, w = source.shape[:2]
    left, top = max(0, x), max(0, y)
    right, bottom = min(dest.shape[1], x + w), min(dest.shape[0], y + h)
    if left < right and top < bottom:
        dest[top:bottom, left:right] = source[top-y:bottom-y, left-x:right-x]
    return dest


def extract_square_crop(canvas_rgba, box, fill_rgba):
    x, y, size = box
    dest = np.full((size, size, 4), fill_rgba, np.uint8)
    return _copy_region(np.asarray(canvas_rgba), dest, -x, -y)


def paste_crop_to_canvas(crop_rgba, box, w, h):
    x, y, size = box
    crop = np.asarray(crop_rgba)
    if crop.shape != (size, size, 4):
        raise ValueError("crop size must match box")
    return _copy_region(crop, np.zeros((h, w, 4), np.uint8), x, y)


def clean_native_alpha(rgba, threshold=16):
    out = np.array(rgba, copy=True)
    out[out[..., 3] < threshold] = 0
    return out


def chroma_key_to_rgba(rgb, bg_hex="#00FF00"):
    if bg_hex not in ("#00FF00", "#FF00FF"):
        raise ValueError("unsupported chroma key")
    colors = np.asarray(rgb)[..., :3]
    if bg_hex == "#00FF00":
        alpha, fg = green_matte(colors, (0, 255, 0))
    else:
        colors = colors.astype(np.float32)
        r, g, b = colors.transpose(2, 0, 1)
        key = np.array([1, 0, 1], np.float32)
        alpha = 255 - np.maximum(np.minimum(r, b) - g, 0)
        fg = (colors - (255 - alpha[..., None]) * key) * (255 / np.maximum(alpha[..., None], 1))
    # Keep faint connected silver strands while rejecting isolated key noise.
    threshold = 4 if bg_hex == "#00FF00" else 16
    _, labels, stats, _ = cv2.connectedComponentsWithStats((alpha >= threshold).astype(np.uint8))
    keep = stats[:, cv2.CC_STAT_AREA] >= 10
    keep[0] = False
    out = np.dstack((fg, alpha)).clip(0, 255).round().astype(np.uint8)
    out[~keep[labels]] = 0
    return out


def black_bg_highlight_to_rgba(rgb, noise_threshold=5):
    colors = np.asarray(rgb, dtype=np.float32)[..., :3]
    alpha = colors.max(axis=2)
    fg = colors * (255 / np.maximum(alpha[..., None], 1))
    out = np.dstack((fg, alpha)).round().astype(np.uint8)
    out[alpha < noise_threshold] = 0
    return out


def white_bg_shadow_to_rgba(rgb, noise_threshold=3):
    out = black_bg_highlight_to_rgba(255 - np.asarray(rgb), noise_threshold=0)
    out[..., :3] = 255 - out[..., :3]
    return clean_native_alpha(out, noise_threshold)


def build_rear_hair_reference(source_rgba, front_hair_layers, fill_rgba):
    out = np.array(source_rgba, copy=True)
    for layer in front_hair_layers:
        out[np.asarray(layer)[..., 3] >= 128] = fill_rgba
    return out


def choose_api_image_size(target_long_px, requested="auto", blend="normal"):
    if requested != "auto":
        if requested not in ("1K", "2K", "4K", "8K"):
            raise ValueError("invalid image size")
        return requested
    if blend in ("multiply", "linear_dodge", "screen"):
        target_long_px = min(target_long_px, 2048)
    return next((f"{k}K" for k in (1, 2, 4) if target_long_px <= k * 1024), "8K")


def choose_aspect_ratio(w, h):
    if min(w, h) <= 0:
        raise ValueError("invalid canvas size")
    ratios = [(1, 1), (2, 3), (3, 4), (4, 5), (9, 16), (1, 4), (1, 8)]
    ratios += [(b, a) for a, b in ratios[1:]]
    ratios.append((21, 9))
    x, y = min(ratios, key=lambda pair: abs(np.log(w * pair[1] / (h * pair[0]))))
    return f"{x}:{y}"


def stitch_nine_view_sheet(views, cell_size=512):
    sheet = Image.new("RGBA", (cell_size * 3, cell_size * 3))
    for i, key in enumerate("ul u ur l c r dl d dr".split()):
        view = views[key]
        if not isinstance(view, Image.Image):
            view = Image.fromarray(view)
        cell = ImageOps.pad(view.convert("RGBA"), (cell_size, cell_size))
        sheet.paste(cell, (i % 3 * cell_size, i // 3 * cell_size))
    return sheet
