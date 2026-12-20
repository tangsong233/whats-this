"""Static coverage checks before rigging. Texture checks and previews share a render."""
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


_LUMA = np.float32([[.2126, .7152, .0722]])


def _luma(rgb):
    return cv2.transform(rgb[..., :3].astype(np.float32), _LUMA)


def _gradient_corr(a, b, solid, stride):
    mask = solid[::stride, ::stride]
    valid = (mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1]
             & mask[1:-1, :-2] & mask[1:-1, 2:])
    n = int(np.count_nonzero(valid))
    if n < 64:
        return None, n

    def gradients(img):
        lum = _luma(img[::stride, ::stride])
        return ((lum[1:-1, 2:] - lum[1:-1, :-2])[valid],
                (lum[2:, 1:-1] - lum[:-2, 1:-1])[valid])

    fx, fy = gradients(a)
    fn2 = np.sum(fx*fx + fy*fy, dtype=np.float64)
    if fn2 < 64*n:
        return None, n
    bx, by = gradients(b)
    bn2 = np.sum(bx*bx + by*by, dtype=np.float64)
    if bn2 < 16*n:
        return None, n
    dot = np.sum(fx*bx + fy*by, dtype=np.float64)
    return float(dot / math.sqrt(fn2 * bn2)), n


def _imprints(regions, result):
    best = None
    pairs = []
    for i, (front, _, (fy, fx)) in enumerate(regions):
        for back, _, (by, bx) in regions[:i]:
            x, y = max(fx.start, bx.start), max(fy.start, by.start)
            w, h = min(fx.stop, bx.stop)-x, min(fy.stop, by.stop)-y
            if min(w, h) < 24:
                continue
            st = max(2, min(4, max(w, h)//160))
            area = np.s_[y:y+h:st, x:x+w:st]
            a, b = front.rgba[area], back.rgba[area]
            corr, n = _gradient_corr(a, b, (a[..., 3] >= 240) & (b[..., 3] >= 240), 1)
            if corr is None:
                continue
            best = corr if best is None else max(best, corr)
            if corr > .72:
                pairs.append(dict(front_id=front.spec.id, front_name=front.spec.name,
                                  back_id=back.spec.id, back_name=back.spec.name,
                                  corr=corr, samples=n))
    result["max_imprint_corr"] = round(best, 4) if best is not None else 0.0
    result["imprint_pairs"] = sorted(pairs, key=lambda p: -p["corr"])
    for row in pairs:
        row["corr"] = round(row["corr"], 4)


def _structure(regions):
    checks = dict(jaw_jitter_pct=None, back_hair_face_cov_pct=None,
                  back_hair_face_hole_pct=None, min_visible_texture_ratio=None,
                  worst_texture_layer=None, smoothed_layers=[])
    face = next((l for l, k, _ in regions if k == "face_base" or l.spec.role == "face"), None)
    back = next((l for l, k, _ in regions if k == "hair_back" or l.spec.role == "hair_back"), None)
    if face is None:
        return checks
    solid = face.rgba[..., 3] >= 128
    x, y, w, h = cv2.boundingRect(solid.view(np.uint8))
    if not w:
        return checks
    jaw = solid[y+h//2:y+h, x:x+w]
    present = jaw.any(axis=1)
    jit = jn = 0
    for rows in (jaw, jaw[:, ::-1]):
        arr = np.where(present, rows.argmax(axis=1), -1)
        for k in range(2, len(arr)-5):
            left, mid, right = arr[k-1:k+2]
            if min(left, mid, right) >= 0 and abs(right-left) <= 6:
                jn += 1
                jit += int(abs(2*mid-left-right) >= 2)
    if jn >= 30:
        checks["jaw_jitter_pct"] = round(100*jit/jn, 2)
    count = int(np.count_nonzero(solid))
    if back is not None and count >= 64:
        hair = back.rgba[..., 3] >= 128
        # A padded exterior joins all border-connected empty components.
        void = np.pad((~hair).view(np.uint8), 1, constant_values=1)
        cv2.floodFill(void, None, (0, 0), 0, flags=4)
        checks["back_hair_face_cov_pct"] = float(round(100*np.count_nonzero(hair & solid)/count, 2))
        checks["back_hair_face_hole_pct"] = float(round(100*np.count_nonzero(void[1:-1, 1:-1] & solid)/count, 2))
    return checks


def _texture(owner, regions, reference, comp, checks):
    size = min(owner.shape)
    rad = max(2, min(8, size//256))
    minimum = max(256, (size//64)**2)
    opaque = (reference[..., 3] >= 245) & (comp[..., 3] >= 245)
    safe = cv2.erode(opaque.view(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    best = math.inf
    for i, (layer, _, roi) in enumerate(regions, 1):
        inside = cv2.erode((owner[roi] == i).view(np.uint8), None, iterations=rad,
                           borderType=cv2.BORDER_CONSTANT, borderValue=0)
        mask = inside & safe[roi]
        pixels = cv2.countNonZero(mask)
        if pixels < minimum:
            continue

        def rms(image):
            lap = cv2.Laplacian(_luma(image[roi]), cv2.CV_32F)
            return cv2.norm(lap, cv2.NORM_L2, mask) / math.sqrt(pixels)

        ro = rms(reference)
        if ro < 2:
            continue
        ratio = rms(comp)/ro
        spec = layer.spec
        if ratio < best:
            best = ratio
            checks.update(min_visible_texture_ratio=round(ratio, 3), worst_texture_layer=spec.id)
        if ratio < .72:
            mae = sum(cv2.mean(cv2.absdiff(reference[roi], comp[roi]), mask)[:3])/3
            if mae > 1.5:
                checks["smoothed_layers"].append(dict(id=spec.id, name=spec.name, lap_ratio=round(ratio, 3),
                                                      mae=round(mae, 3), pixels=pixels))
    checks["smoothed_layers"].sort(key=lambda row: row["lap_ratio"])


def _previews(out, comp, exposed, stray, result):
    out.mkdir(parents=True, exist_ok=True)
    rgba = Image.fromarray(comp)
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


def _component_sizes(alpha):
    _, _, stats, _ = cv2.connectedComponentsWithStats((alpha >= 16).view(np.uint8), connectivity=8)
    return stats[1:, cv2.CC_STAT_AREA]


def _integrity(regions, reference, raw_layers, checks):
    raw = {l.spec.id: l for l in raw_layers} if raw_layers is not None else {}
    checks.update(fragmented_layers=[], max_layer_components=0, worst_fragmented_layer=None,
                  semi_ring_leak_pixels=0, semi_ring_layers=[])
    above = np.ones(reference.shape[:2], np.float32) if reference is not None else None
    for layer, _, roi in reversed(regions):
        spec = layer.spec
        tile = layer.rgba[roi]
        sizes = _component_sizes(tile[..., 3])
        count, tiny = len(sizes), int((sizes < 64).sum())
        if count > checks["max_layer_components"]:
            checks.update(max_layer_components=count, worst_fragmented_layer=spec.id)
        inflated = False
        if count >= 5 and spec.id in raw:
            baseline = len(_component_sizes(raw[spec.id].rgba[..., 3]))
            inflated = count >= 3 * baseline
        if inflated or (count >= 6 and tiny >= 4):
            checks["fragmented_layers"].append(dict(id=spec.id, name=spec.name,
                                                    components=count, tiny_components=tiny))
        if above is None:
            continue
        # Accumulate transmittance so overlapping soft edges stay fractional.
        alpha = tile[..., 3].astype(np.float32) * (spec.opacity / 255.)
        trans = above[roi]
        solid = alpha >= 1
        buried = solid & (trans == 0)
        ring = solid & (trans > 0) & (trans < 1)
        pixels = int(ring.sum())
        if pixels >= 16 and buried.sum() >= 64:
            diff = cv2.absdiff(tile[..., :3], reference[roi][..., :3])
            if diff[buried].mean() >= 18 and diff[ring].mean() <= 4:
                checks["semi_ring_layers"].append(dict(id=spec.id, name=spec.name, pixels=pixels))
                checks["semi_ring_leak_pixels"] += pixels
        trans *= 1 - alpha


def audit_layers_pre_rig(layers, reference=None, *, out_dir=None, face_width=None, raw_layers=None) -> dict:
    layers = sorted(layers, key=lambda l: l.spec.z_index)
    visible = [l for l in layers
               if l.spec.visible and not l.spec.alternative and l.spec.opacity > 0
               and l.spec.blend_mode == "normal"]
    result = dict(scale=0.0, total_exposed_pixels=0, exposure_layers=[], total_far_stray_pixels=0,
                  far_stray_chunks=[], cyan_preview_path=None, exposure_map_path=None,
                  imprint_pairs=[], max_imprint_corr=0.0, structure_checks={})
    if not visible:
        return result
    if face_width is not None and (not math.isfinite(face_width) or face_width <= 0):
        raise ValueError("face_width must be finite and positive")
    h, w = visible[0].rgba.shape[:2]
    coverage = np.zeros((h, w), np.uint16)
    owner = np.zeros_like(coverage) if reference is not None else None
    bounds = {}
    regions = []
    for layer in visible:
        spec = layer.spec
        key = re.sub(r"^[0-9]+(?:[a-zA-Z](?=[_ -]))?[_ -]*", "", spec.id)
        alpha = cv2.extractChannel(layer.rgba, 3)
        x, y, bw, bh = cv2.boundingRect(alpha)
        if not bw:
            bounds[id(layer)] = None
            continue
        roi = np.s_[y:y+bh, x:x+bw]
        bounds[id(layer)] = roi
        solid = alpha[roi] >= 128
        coverage[roi] += solid
        if face_width is None and (spec.role == "face" or key == "face_base"):
            face_width = cv2.boundingRect(solid.view(np.uint8))[2] or None
        regions.append((layer, key, roi))
        if owner is not None:
            owner[roi][solid] = len(regions)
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
    _imprints(regions, result)
    checks = result["structure_checks"] = _structure(regions)
    _integrity(regions, reference, raw_layers, checks)
    if reference is not None or out_dir is not None:
        comp = composite(layers, reference if reference is not None else visible[0].rgba, regions=bounds)
    if reference is not None:
        _texture(owner, regions, reference, comp, checks)
    if out_dir is not None:
        _previews(Path(out_dir), comp, exposed, stray, result)
    return result
