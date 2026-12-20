"""Canvas-sized straight RGBA arrays. Input order breaks z-index ties."""
from dataclasses import dataclass

import cv2
import numpy as np

from ..schema.project import LayerRestoreReport, LayerSpec


@dataclass
class Layer:
    spec: LayerSpec
    rgba: np.ndarray


def composite(layers, reference, *, regions=None):
    # Premultiplied source-over with a separable blend on the overlap.
    canvas = np.zeros(reference.shape[:2] + (4,), np.float32)
    for layer in sorted(layers, key=lambda l: l.spec.z_index):
        s = layer.spec
        if not s.visible or s.alternative:
            continue
        if regions is not None and id(layer) in regions:
            area = regions[id(layer)]
            if area is None:
                continue
        else:
            x, y, w, h = cv2.boundingRect(cv2.extractChannel(layer.rgba, 3))
            if not w:
                continue
            area = np.s_[y:y+h, x:x+w]
        dst_tile = canvas[area]
        tile = layer.rgba[area]
        if s.blend_mode == "normal" and s.opacity == 1:
            # Most artwork is opaque or empty. Blend only the antialiased rim.
            channel = cv2.extractChannel(tile, 3)
            cv2.copyTo(tile.astype(np.float32) / 255, (channel == 255).view(np.uint8), dst_tile)
            points = cv2.findNonZero(cv2.inRange(channel, 1, 254))
            if points is not None:
                rim = tuple(points.reshape(-1, 2).T[::-1])
                source = tile[rim]
                a = source[:, 3:] * np.float32(1/255)
                premul = source.astype(np.float32) / 255
                premul[:, :3] *= a
                premul[:, 3:] = a
                dst_tile[rim] = premul + dst_tile[rim] * (1-a)
            continue
        rgb, alpha = dst_tile[..., :3], dst_tile[..., 3:]
        src = tile[..., :3].astype(np.float32) / 255
        a = tile[..., 3:] * np.float32(s.opacity / 255)
        if s.blend_mode != "normal":
            dst = np.divide(rgb, alpha, out=np.zeros_like(rgb), where=alpha > 0)
            match s.blend_mode:
                case "multiply":
                    blend = src * dst
                case "screen":
                    blend = src + dst - src * dst
                case "linear_dodge":
                    blend = np.minimum(1, src + dst)
                case "overlay":
                    blend = np.where(dst <= .5, 2 * src * dst, 1 - 2 * (1-src) * (1-dst))
            src = (1-alpha) * src + alpha * blend
        rgb[:] = src * a + rgb * (1-a)
        alpha[:] = a + alpha * (1-a)
    alpha = cv2.extractChannel(canvas, 3)
    points = cv2.findNonZero(((alpha > 0) & (alpha != 1)).view(np.uint8))
    if points is not None:
        translucent = tuple(points.reshape(-1, 2).T[::-1])
        canvas[..., :3][translucent] /= alpha[translucent][:, None]
    return cv2.convertScaleAbs(canvas, alpha=255)


def _rgb_diff(image, reference, white_background):
    def on_white(rgba):
        rgb = rgba[..., :3].astype(np.uint16)
        return (255 - ((255-rgb)*rgba[..., 3:4]+127)//255).astype(np.uint8)
    return (cv2.absdiff(on_white(image), on_white(reference)) if white_background else
            cv2.absdiff(image[..., :3], reference[..., :3]))


def layer_error_diagnostics(layers, composite_rgba, reference_rgba, *, white_background=False):
    diff = _rgb_diff(composite_rgba, reference_rgba, white_background)
    foreground = reference_rgba[..., 3] > 0
    owners = np.zeros(foreground.shape, np.int32)
    stack = sorted((l for l in layers if l.spec.visible and not l.spec.alternative
                    and l.spec.opacity > 0), key=lambda l: l.spec.z_index)
    for i, layer in enumerate(stack, 1):
        owners[layer.rgba[..., 3] >= 128] = i
    ids = owners[foreground]
    errors = diff[foreground]
    peak = errors.max(axis=1)
    counts = np.bincount(ids, minlength=len(stack) + 1)
    totals = np.bincount(ids, weights=errors.sum(axis=1), minlength=len(counts))
    rows = [{"id": layer.spec.id, "name": layer.spec.name, "visible_pixels": int(counts[i]),
             "mae": float(totals[i] / (3 * counts[i]))}
            for i, layer in enumerate(stack, 1) if counts[i]]
    return {
        "p99_max_channel_diff": float(np.percentile(peak, 99)) if peak.size else 0.0,
        "pct_pixels_le8": float((peak <= 8).mean() * 100) if peak.size else 0.0,
        "unassigned_pixels": int(counts[0]),
        "unassigned_mae": float(totals[0] / (3 * counts[0])) if counts[0] else None,
        "visible_layers": sorted(rows, key=lambda row: row["mae"], reverse=True),
    }


def quality(image, reference, *, white_background=False):
    diff = _rgb_diff(image, reference, white_background)
    foreground = reference[..., 3] > 0
    mae = float(diff[foreground].mean()) if foreground.any() else 0.0
    return mae, cv2.convertScaleAbs(diff, alpha=5)


def find_shift(image, reference, blocked, limit):
    h, w = blocked.shape
    target = (reference[..., 3] >= 220) & ~blocked
    opaque = image[..., 3] >= 220
    x, y, bw, bh = cv2.boundingRect(opaque.astype(np.uint8))
    src = np.ascontiguousarray(image[..., :3])
    ref = np.ascontiguousarray(reference[..., :3])

    def score(dx, dy):
        left, right = max(x, -dx), min(x+bw, w-dx)
        top, bottom = max(y, -dy), min(y+bh, h-dy)
        if right <= left or bottom <= top:
            return np.inf
        a = np.s_[top:bottom, left:right]
        b = np.s_[top+dy:bottom+dy, left+dx:right+dx]
        mask = (opaque[a] & target[b]).astype(np.uint8)
        if cv2.countNonZero(mask) < 64:
            return np.inf
        return sum(cv2.mean(cv2.absdiff(src[a], ref[b]), mask)[:3]) / 3

    baseline = score(0, 0)
    if not np.isfinite(baseline) or baseline < .5:
        return 0, 0
    best = (baseline, 0, 0, 0)
    for dy in range(-min(limit, h-1), min(limit, h-1)+1):
        for dx in range(-min(limit, w-1), min(limit, w-1)+1):
            if dx or dy:
                best = min(best, (score(dx, dy), dx*dx + dy*dy, dx, dy))
    return best[2:] if baseline - best[0] >= .5 else (0, 0)


def skip_reason(s):
    if s.alternative:
        return "expression_alt"
    if not s.visible:
        return "hidden"
    if s.blend_mode != "normal":
        return s.blend_mode
    if s.restore_policy == "keep":
        return "keep"


def protected(mask):
    return cv2.dilate(mask.astype(np.uint8), None).astype(bool)


def restore_layers(layers, reference, *, max_shift=None, color_tolerance=45.0):
    h, w = reference.shape[:2]
    if max_shift is None:
        max_shift = max(2, min(8, round(max(w, h) / 512)))
    if max_shift < 0 or not 0 <= color_tolerance < np.inf:
        raise ValueError("invalid max_shift or color_tolerance")
    blocked = np.zeros((h, w), bool)
    nose_mask = np.zeros_like(blocked)
    reports = []
    for layer in reversed(sorted(layers, key=lambda l: l.spec.z_index)):
        s = layer.spec
        report = LayerRestoreReport(id=s.id, skipped_reason=skip_reason(s))
        reports.append(report)
        if not s.visible or s.alternative:
            continue
        if not report.skipped_reason and s.restore_policy in ("align", "align_restore") and max_shift:
            dx, dy = find_shift(layer.rgba, reference, blocked, max_shift)
            if dx or dy:
                layer.rgba = cv2.warpAffine(
                    layer.rgba, np.float32([[1, 0, dx], [0, 1, dy]]),
                    (w, h), flags=cv2.INTER_NEAREST, borderValue=0,
                )
                report.dx, report.dy, report.aligned = dx, dy, True
        image = layer.rgba
        alpha = image[..., 3]
        if not report.skipped_reason and s.restore_policy in ("restore", "align_restore"):
            core = cv2.erode((alpha >= 245).astype(np.uint8), None,
                             borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
            guard = protected(blocked)
            if s.role == "face" and nose_mask.any():
                r = max(4, min(12, round(min(h, w)/160)))
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
                guard |= cv2.dilate(nose_mask.view(np.uint8), kernel).astype(bool)
            report.occluded_protected_pixels = int(np.count_nonzero(guard & core))
            diff = cv2.absdiff(image[..., :3], reference[..., :3])
            restore = core & ~guard & (reference[..., 3] >= 245)
            restore &= diff.max(axis=2) <= color_tolerance
            image[restore, :3] = reference[restore, :3]
            report.restored_pixels = int(restore.sum())
        if s.opacity > 0:
            blocked |= alpha > 0
            if "nose" in s.id.lower() or "nose" in s.name.lower() or "鼻" in s.name:
                nose_mask |= alpha > 0
    return reports


def reference_content(reference):
    """Artwork pixels: opaque alpha when the reference is transparent, else non-white."""
    if np.any(reference[..., 3] < 16):
        return reference[..., 3] > 16
    return reference[..., :3].min(axis=2) < 245


def fill_seams(layers, reference, *, min_alpha=16):
    """Paint reference pixels into transparent seams enclosed by visible artwork.

    A split can cut one shape along a neighbour's silhouette; after matting the two
    edges leave a thin gap nobody owns, which reads as a hole in the composite.  The
    gap goes to the layer touching most of its boundary, coloured from the reference.
    """
    h, w = reference.shape[:2]
    visible = [l for l in sorted(layers, key=lambda l: l.spec.z_index)
               if l.spec.visible and not l.spec.alternative and l.spec.opacity > 0]
    if not visible:
        return {}
    cover = np.zeros((h, w), np.uint8)
    for layer in visible:
        np.maximum(cover, layer.rgba[..., 3], out=cover)
    count, labels = cv2.connectedComponents((cover <= min_alpha).astype(np.uint8))
    interior = np.ones(count, bool)
    interior[0] = False
    interior[labels[[0, -1], :]] = False
    interior[labels[:, [0, -1]]] = False
    seams = interior[labels] & reference_content(reference)
    if not seams.any():
        return {}
    stats = {}
    for index in range(1, count):
        region = seams & (labels == index)
        if not region.any():
            continue
        ring = cv2.dilate(region.astype(np.uint8), None).astype(bool) & ~region
        owner = max(visible, key=lambda l: (int(np.count_nonzero(ring & (l.rgba[..., 3] > min_alpha))),
                                            l.spec.z_index))
        owner.rgba[region] = reference[region]
        stats[owner.spec.id] = stats.get(owner.spec.id, 0) + int(region.sum())
    return stats
