"""Static coverage checks before rigging. Only optional previews need a render."""
import math
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..postprocess.edge_cleaner import FINE_PARTS
from ..postprocess.pixel_restorer import composite


_SHIFTS = (
    (("side_hair", "temple"), (24, 6)),
    (("bangs", "ahoge", "hair_crown"), (14, 8)),
    (("hair_back",), (26, 8)),
    (("iris", "sclera", "lash", "brow", "mouth"), (10, 6)),
    (("nose",), (12, 6)),
    (("arm_", "hand"), (16, 8)),
    (("skirt_front", "outer_front"), (14, 6)),
)


def _holes(alpha, coverage, inside, dx, dy):
    mask = alpha >= 128
    # A pixel survives all four translations iff all four neighbours cover it.
    safe = np.zeros_like(mask)
    h, w = mask.shape
    if 2 * dx < w and 2 * dy < h:
        safe[dy:-dy, dx:-dx] = (mask[dy:-dy, :-2*dx] & mask[dy:-dy, 2*dx:]
                                & mask[:-2*dy, dx:-dx] & mask[2*dy:, dx:-dx])
    hole = inside & mask & (coverage == 1) & ~safe
    return cv2.morphologyEx(hole.view(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def _strays(alpha, union):
    n, labels, stats, centers = cv2.connectedComponentsWithStats((alpha > 48).view(np.uint8), connectivity=8)
    if n <= 2:
        return None
    sizes = stats[:, cv2.CC_STAT_AREA]
    main = 1 + sizes[1:].argmax()
    distance = np.hypot(*(centers - centers[main]).T)
    far = ((sizes >= max(30, int(0.005 * sizes[main])))
           & (distance > 0.55 * max(stats[main, 2:4])))
    far[0] = False
    if far.any():
        union |= far[labels]
        chunks = sizes[far]
        return dict(chunk_count=int(chunks.size), chunk_pixels=int(chunks.sum()),
                    largest_chunk_pixels=int(chunks.max()))


def _previews(out, layers, reference, exposed, stray, result):
    out.mkdir(parents=True, exist_ok=True)
    rgba = Image.fromarray(composite(layers, reference if reference is not None else layers[0].rgba))
    for field, filename, color in (
        ("cyan_preview_path", "pre_rig_cyan.png", (78, 205, 235)),
        ("exposure_map_path", "pre_rig_exposure.png", (255, 255, 255)),
    ):
        image = Image.new("RGB", rgba.size, color)
        image.paste(rgba, mask=rgba.getchannel("A"))
        if field == "exposure_map_path":
            for mask, tint, strength in ((exposed, (255, 0, 200), .70), (stray, (255, 190, 0), .75)):
                image.paste(tint, (0, 0, *rgba.size), Image.fromarray(mask * np.uint8(round(255 * strength))))
        image.thumbnail((1280, 1280))
        image.save(out / filename)
        result[field] = str(out / filename)


def audit_layers_pre_rig(layers, reference=None, *, out_dir=None, face_width=None) -> dict:
    visible = [l for l in sorted(layers, key=lambda l: l.spec.z_index)
               if l.spec.visible and not l.spec.alternative and l.spec.opacity > 0
               and l.spec.blend_mode == "normal"]
    result = dict(scale=0.0, total_exposed_pixels=0, exposure_layers=[], total_far_stray_pixels=0,
                  far_stray_chunks=[], cyan_preview_path=None, exposure_map_path=None)
    if not visible:
        return result
    if face_width is not None and (not math.isfinite(face_width) or face_width <= 0):
        raise ValueError("face_width must be finite and positive")
    h, w = visible[0].rgba.shape[:2]
    coverage = np.zeros((h, w), np.uint16)
    regions = []
    for layer in visible:
        spec = layer.spec
        key = re.sub(r"^[0-9]+[_ -]*", "", spec.id)
        alpha = cv2.extractChannel(layer.rgba, 3)
        x, y, bw, bh = cv2.boundingRect(alpha)
        if not bw:
            continue
        roi = np.s_[y:y+bh, x:x+bw]
        solid = alpha[roi] >= 128
        coverage[roi] += solid
        if face_width is None and (spec.role == "face" or key == "face_base"):
            face_width = cv2.boundingRect(solid.view(np.uint8))[2] or None
        regions.append((layer, key, roi))
    scale = max(.25, face_width / 335.0 if face_width else w / 1024.0)
    result["scale"] = float(scale)
    inside = cv2.erode((coverage > 0).view(np.uint8), np.ones((5, 5), np.uint8)) > 0
    exposed = np.zeros_like(inside)
    stray = np.zeros_like(inside)
    for layer, key, roi in regions:
        spec = layer.spec
        alpha = layer.rgba[..., 3]
        if not key.startswith(FINE_PARTS):
            chunks = _strays(alpha[roi], stray[roi])
            if chunks:
                result["far_stray_chunks"].append(dict(id=spec.id, name=spec.name, **chunks))
        shift = next((pair for prefixes, pair in _SHIFTS
                      if key.startswith(prefixes) or spec.role in prefixes),
                     (10, 6) if spec.role == "eye" else None)
        if shift:
            dx, dy = (max(1, round(base * scale)) for base in shift)
            pad = max(dx, dy)
            area = tuple(slice(max(0, s.start-pad), min(limit, s.stop+pad))
                         for s, limit in zip(roi, (h, w)))
            hole = _holes(alpha[area], coverage[area], inside[area], dx, dy)
            pixels = int(hole.sum())
            if pixels > 20:
                exposed[area] |= hole
                result["exposure_layers"].append(dict(id=spec.id, name=spec.name,
                                                      exposed_pixels=pixels, shift=[dx, dy]))
    result["exposure_layers"].sort(key=lambda row: row["exposed_pixels"], reverse=True)
    result["far_stray_chunks"].sort(key=lambda row: row["chunk_pixels"], reverse=True)
    result["total_exposed_pixels"] = int(exposed.sum())
    result["total_far_stray_pixels"] = int(stray.sum())
    if out_dir is not None:
        _previews(Path(out_dir), layers, reference, exposed, stray, result)
    return result
