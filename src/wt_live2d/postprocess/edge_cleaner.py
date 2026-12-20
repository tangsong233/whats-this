"""按 Kota-Ohno/seethrough-live2d-pipeline (MIT) 的算法说明改编。"""
import cv2
import numpy as np


FINE_PARTS = ("lash_", "brow_", "hairpins", "eye_hl_", "mouth_", "blush", "ear_",
              "hat", "back_acc", "iris_", "sclera_", "nose", "ahoge")


def _speck_candidates(mask, limit, relative, min_main_area):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    if w * h < max(1, min_main_area):
        return None
    roi = np.s_[y:y+h, x:x+w]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask[roi].astype(np.uint8), connectivity=8)
    if n <= 2:
        return None
    areas = stats[:, cv2.CC_STAT_AREA]
    main = 1 + areas[1:].argmax()
    if areas[main] < min_main_area:
        return None
    remove = (areas <= limit) & (areas < areas[main] * relative)
    remove[[0, main]] = False
    if remove.any():
        return roi, labels, stats, remove
    return None


def _remove_specks(target, mask, limit, relative, min_main_area, protected=None):
    """Remove whole islands in-place from either an ownership mask or an RGBA copy."""
    empty = {"removed_components": 0, "removed_pixels": 0}
    candidates = _speck_candidates(mask, limit, relative, min_main_area)
    if candidates is None:
        return empty
    roi, labels, stats, remove = candidates
    areas = stats[:, cv2.CC_STAT_AREA]
    if protected is not None:
        remove[labels[protected[roi]]] = False
    if remove.any():
        target[roi][remove[labels]] = 0
    return {"removed_components": int(remove.sum()), "removed_pixels": int(areas[remove].sum())}


def prune_isolated_specks(rgba: np.ndarray, *, min_area: int = 16, max_rel_area: float = .002,
                          alpha_threshold: int = 16, max_area: int | None = None,
                          min_main_area: int = 0,
                          protected: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Keep islands meeting either size threshold or touching a protected pixel."""
    out = rgba.copy()
    limit = min_area - 1 if max_area is None else max_area
    stats = _remove_specks(out, rgba[..., 3] > alpha_threshold, limit, max_rel_area, min_main_area, protected)
    return out, stats


def ellipse(radius):
    size = radius * 2 + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def interior(mask, radius):
    return cv2.erode(mask.astype(np.uint8), ellipse(radius),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def refine_edges_with_matte(layers, reference_rgba, ramp=48, core_erosion=3):
    if ramp <= 0 or core_erosion < 0:
        raise ValueError("invalid matte parameters")
    ref_alpha = reference_rgba[..., 3]
    if ref_alpha.min() < 250:
        matte = ref_alpha
        core = interior(ref_alpha > 10, core_erosion)
    else:
        distance = 255 - reference_rgba[..., :3].min(axis=2)
        matte = np.rint(np.minimum(distance / ramp, 1) * 255).astype(np.uint8)
        core = interior(distance > 10, core_erosion)
    counts = {}
    for layer in layers:
        alpha = layer.rgba[..., 3]
        trim = (alpha > matte) & ~core & (not layer.spec.alternative)
        counts[layer.spec.id] = int(trim.sum())
        alpha[trim] = matte[trim]
        spec = layer.spec
        key = spec.id.lstrip("0123456789_")
        if (spec.visible and not spec.alternative and spec.blend_mode == "normal"
                and spec.role not in ("shadow", "highlight") and not key.startswith(FINE_PARTS)):
            removed = _remove_specks(layer.rgba, alpha > 16, 60, .002, 4000)
            counts[spec.id] += removed["removed_pixels"]
    return counts


def clean_face_layer(face_rgba, eye_layer_alphas, contour_erosion=6, eye_dilation=3):
    result = face_rgba.copy()
    rgb = np.ascontiguousarray(result[..., :3])
    safe = interior(result[..., 3] >= 245, contour_erosion)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel = ellipse(4)
    dark = safe & (cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel) > 18)
    bright = safe & (cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel) > 24)
    closed = cv2.morphologyEx(rgb, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(rgb, cv2.MORPH_OPEN, kernel)
    rgb[dark] = closed[dark]
    rgb[bright] = opened[bright]
    patch = (dark | bright).astype(np.uint8)
    seam = safe & (cv2.morphologyEx(patch, cv2.MORPH_GRADIENT, ellipse(1)) > 0)
    rgb[seam] = cv2.GaussianBlur(rgb, (3, 3), .65)[seam]

    eyes = np.zeros_like(gray)
    for alpha in eye_layer_alphas:
        eyes |= (alpha > 8).astype(np.uint8)
    if eyes.any():
        eyes = cv2.dilate(eyes, ellipse(eye_dilation))
        eyes[result[..., 3] == 0] = 0
        rgb = cv2.inpaint(rgb, eyes, 5, cv2.INPAINT_TELEA)
    result[..., :3] = rgb
    return result, {"line_pixels": int(patch.sum()), "eye_pixels": int(eyes.sum())}


# Neighbours in row-major order, skipping the centre (NW is bit zero).
_RING = np.array([(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if y or x])


def build_simple_point_lut() -> np.ndarray:
    """Exactly one 8-component and one 4-component adjacent to the centre."""
    fg = (np.arange(256)[:, None] & (1 << np.arange(8))) != 0
    delta = np.abs(_RING[:, None] - _RING)
    simple = np.ones(256, bool)
    for vertices, links, adjacent in (
        (fg, delta.max(2) <= 1, np.ones(8, bool)),
        (~fg, delta.sum(2) <= 1, np.abs(_RING).sum(1) == 1),
    ):
        targets = vertices & adjacent
        reached = targets & (targets.cumsum(1) == 1)
        for _ in range(7):
            reached = (reached @ links) & vertices
        simple &= targets.any(1) & (~targets | reached).all(1)
    return simple


_SIMPLE = build_simple_point_lut()
_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def _project(color, donor):
    """Least squares coverage in colour space relative to the backdrop."""
    power = (donor * donor).sum(1)
    ratio = (color * donor).sum(1) / np.maximum(power, 1)
    error = np.abs(color - ratio[:, None] * donor).max(1)
    return ratio, error


def green_matte(rgb, bg):
    """Use opposing samples along a strand, with a neutral prior for isolated ridges."""
    bg = np.asarray(bg, np.float32)
    r, g, b = rgb.transpose(2, 0, 1).astype(np.float32)
    strength = bg[1] - (bg[0] + bg[2]) * .5
    spill = g - (r + b) * .5
    # Saturated foreground colours need not be neutral.
    spill = np.where(np.abs(r-b) <= 24, spill,
                     g - np.maximum(r-bg[0], b-bg[2]) - (bg[0]+bg[2])*.5)
    base = np.clip(1 - spill / strength, 0, 1)
    del r, g, b, spill
    alpha = base.copy()
    ys, xs = np.nonzero((base > 0) & (base < 1))
    h, w = base.shape
    for start in range(0, len(ys), 65536):
        y, x = ys[start:start+65536], xs[start:start+65536]
        c = rgb[y, x] - bg
        best = np.full(len(y), np.inf, np.float32)
        for dy, dx in _DIRECTIONS:
            for step in (1, 2, 3, 5, 8):
                iy, ix = dy * step, dx * step
                ok = (y >= iy) & (y < h-iy) & (x >= abs(ix)) & (x < w-abs(ix))
                idx = np.flatnonzero(ok)
                u, v = y[idx], x[idx]
                plus, minus = (u+iy, v+ix), (u-iy, v-ix)
                ap, am = base[plus], base[minus]
                valid = (np.maximum(ap, am) >= .96) & (np.minimum(ap, am) < .96)
                if not valid.any():
                    continue
                donor = np.where((ap > am)[:, None], rgb[plus], rgb[minus])[valid] - bg
                idx = idx[valid]
                ratio, error = _project(c[idx], donor)
                score = error + .3 * step
                use = ((ratio > 0) & (ratio < 1) & (error <= 3)
                       & (score < best[idx]) & (np.abs(ratio-base[y[idx], x[idx]]) < .12))
                j = idx[use]
                best[j] = score[use]
                alpha[y[j], x[j]] = ratio[use]
    fg = rgb.astype(np.float32)
    fg -= bg
    fg /= np.maximum(alpha[..., None], 1/255)
    fg += bg
    partial = alpha < .999
    fg[..., 1][partial] = np.minimum(fg[..., 1], np.maximum(fg[..., 0], fg[..., 2]))[partial]
    return np.rint(alpha*255).astype(np.uint8), fg.clip(0, 255).round().astype(np.uint8)


def _backdrop(samples):
    bg = np.median(samples, axis=0).round().astype(np.float32)
    return bg, np.percentile(np.abs(samples-bg).max(1), 95)


def _light_matte(rgb, bg, bottom, edge_band, tol, extra_bg=None):
    h, w = rgb.shape[:2]
    distance = cv2.absdiff(rgb, tuple(map(float, bg))).max(2)
    # Flood from a connected exterior frame. Continue the last scanline so
    # sealed light clothing cannot be reached through the bottom crop.
    free = (distance <= tol).astype(np.uint8)
    if bottom:
        free = cv2.copyMakeBorder(free, 0, 16, 0, 0, cv2.BORDER_REPLICATE)
        free[-1] = 0
    frame = cv2.copyMakeBorder(free, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    cv2.floodFill(frame, None, (0, 0), 2, flags=4)
    inside = frame[1:h+1, 1:w+1] != 2
    if extra_bg is not None:
        extra_bg = np.asarray(extra_bg, dtype=bool)
        if extra_bg.shape != rgb.shape[:2]:
            raise ValueError("extra_bg shape must match the reference image")
        inside &= ~extra_bg
    depth = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
    band = (depth <= edge_band) & (cv2.dilate(depth, np.ones((3, 3), np.uint8)) > 0)
    alpha = inside.astype(np.float32)
    rgb_out = rgb.copy()
    ys, xs = np.nonzero(band & (distance > 0))
    for start in range(0, len(ys), 65536):
        y, x = ys[start:start+65536], xs[start:start+65536]
        c = rgb[y, x] - bg
        a = alpha[y, x]
        best = distance[y, x].copy()
        # Keep the strict fit for normal edges. For tinted, pale outer pixels
        # track the best solid dark donor separately, independent of scan order.
        outer = (depth[y, x] <= 2.25) & (rgb[y, x].min(1) >= 80)
        d = distance[y, x].astype(np.float32)
        min_contrast = np.maximum(150, d+45)
        score = np.full(len(x), np.inf, np.float32)
        donor = np.zeros_like(c)
        coverage = np.zeros_like(a)
        for dy, dx in _DIRECTIONS:
            for step in (1, -1, 2, -2, 3, -3):
                u, v = (y+dy*step).clip(0, h-1), (x+dx*step).clip(0, w-1)
                stronger = (depth[u, v] > depth[y, x]) & (distance[u, v] > distance[y, x])
                idx = np.flatnonzero(stronger)
                if not idx.size:
                    continue
                ink = rgb[u[idx], v[idx]] - bg
                ratio, error = _project(c[idx], ink)
                contrast = distance[u[idx], v[idx]]
                good = (error <= 2 + .025*d[idx]) & (ratio < 1) & (contrast > best[idx])
                j = idx[good]
                a[j] = ratio[good]
                best[j] = distance[u[j], v[j]]
                relative = error / contrast
                match = (outer[idx] & (depth[u[idx], v[idx]] >= 2)
                         & (contrast >= min_contrast[idx]) & (ratio < .8)
                         & (error <= np.maximum(6, .09*contrast)) & (relative < score[idx]))
                j = idx[match]
                score[j] = relative[match]
                donor[j] = ink[match]
                coverage[j] = ratio[match]
        # Another pale fringe pixel can fit exactly but is not solid ink.
        tinted = np.isfinite(score) & ((best < min_contrast) | (-donor.min(1) > best+35.0))
        a[tinted] = coverage[tinted]
        a[a < .045] = 0
        alpha[y, x] = a
        partial = (a > 0) & (a < 1)
        color = bg + c[partial] / np.maximum(.08, a[partial, None])
        rgb_out[y[partial], x[partial]] = color.clip(0, 255).round()
        # Dividing a colour cast by low coverage would magnify it.
        rgb_out[y[tinted], x[tinted]] = bg + donor[tinted]
    # The fringe fit can recover faint coverage even on the background side.
    if extra_bg is not None:
        alpha[extra_bg] = 0
    return np.rint(alpha*255).astype(np.uint8), rgb_out


def solve_reference_matte(reference_rgba: np.ndarray, *, edge_band: float = 2.5,
                          bg_tol: float = 18.0, extra_bg: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    rgb = reference_rgba[..., :3]
    bottom = False
    bg = None
    if reference_rgba[..., 3].min() < 250:
        mode = "alpha"
        alpha, colors = reference_rgba[..., 3].copy(), rgb.copy()
    else:
        bg, spread = _backdrop(np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1])))
        if spread > 28:
            bottom = True
            cut = int(.7 * len(rgb))
            bg, spread = _backdrop(np.concatenate((rgb[0], rgb[:cut, 0], rgb[:cut, -1])))
            if spread > 28:
                raise ValueError("Non-uniform source background")
        if bg[1] - .5*(bg[0]+bg[2]) >= 80:
            mode = "chroma_green"
            alpha, colors = green_matte(rgb, bg)
        elif bg.min() >= 230:
            mode = "light_backdrop"
            alpha, colors = _light_matte(rgb, bg, bottom, edge_band, bg_tol, extra_bg)
        else:
            raise ValueError("Source reconstruction requires transparent, light or green background")
    return alpha, colors, dict(mode=mode, bg_rgb=None if bg is None else bg.astype(int).tolist(),
                               bottom_touched=bottom,
                               semi_alpha_pixels=int(((alpha > 0) & (alpha < 255)).sum()))


def _fit_edges(alpha, editable):
    solid = (alpha >= 128).astype(np.uint8)
    rim = solid - cv2.erode(solid, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(rim)
    h, w = alpha.shape
    # Sample only boundary windows. A view over the whole image costs no patches.
    if min(h, w) < 15 or not len(ys):
        return alpha
    gx = cv2.Sobel(alpha, cv2.CV_16S, 1, 0)[ys, xs]
    gy = cv2.Sobel(alpha, cv2.CV_16S, 0, 1)[ys, xs]
    proposed = alpha.copy()
    windows = np.lib.stride_tricks.sliding_window_view
    t = np.arange(-4, 5, dtype=np.float32)
    for vertical, plane in enumerate((alpha, alpha.T)):
        rows, cols = (xs, ys) if vertical else (ys, xs)
        gradient = gy if vertical else gx
        axis = (np.abs(gy) > np.abs(gx)) == vertical
        view = windows(plane, (9, 15))
        dest = proposed.T if vertical else proposed
        for sign in (1, -1):
            ok = (axis & (gradient*sign > 0) & (rows >= 4) & (rows < plane.shape[0]-4)
                  & (cols >= 7) & (cols < plane.shape[1]-7))
            r, c = rows[ok], cols[ok]
            first = plane[r, c-sign] < 128
            r, c = r[first], c[first]
            for start in range(0, len(r), 8192):
                y, x = r[start:start+8192], c[start:start+8192]
                block = view[y-4, x-7, :, ::sign]
                clean = ((block[:, :, 0] == 0).all(1) & (block[:, :, -1] == 255).all(1)
                         & (block[:, :, 1:] >= block[:, :, :-1]).all((1, 2))
                         & (((block > 0) & (block < 255)).sum(2) <= 2).all(1))
                if not clean.any():
                    continue
                # Integrated scanline mass gives the crossing in pixel-centre coordinates.
                pos = 7.5 - block[clean].sum(2, dtype=np.float32)/255
                intercept = pos.mean(1)
                slope = (pos*t).sum(1)/60
                residual = np.abs(pos - intercept[:, None] - slope[:, None]*t)
                straight = ((np.abs(slope) > .01) & (residual.max(1) <= .56) & (np.abs(slope) <= 1.01)
                            & (np.abs(intercept + .5) <= .6)
                            & ((np.diff(pos) * np.sign(slope[:, None])) >= -.04).all(1))
                y, x = y[clean][straight], x[clean][straight]
                m = np.abs(slope[straight])
                # Exact integral of a clipped linear ramp across a unit square.
                for offset in (-1, 0):
                    d = offset - intercept[straight] + .5
                    lo, hi = d - m/2, d + m/2
                    area = (lo.clip(0, 1) + hi.clip(0, 1)) * .5
                    area = np.where(lo < 0, hi.clip(0)**2 / np.maximum(2*m, 1e-6), area)
                    area = np.where(hi > 1, 1-(1-lo).clip(0)**2 / np.maximum(2*m, 1e-6), area)
                    dest[y, x+offset*sign] = np.rint(255*area.clip(0, 1))

    if editable is not None:
        proposed[~editable] = alpha[~editable]
    # Neighbours in each parity group are disjoint from its centres.
    # Re-evaluate the ring after each group to avoid simultaneous bridge deletion.
    y, x = np.nonzero((proposed >= 128) != solid)
    for parity in range(4):
        group = (y % 2)*2 + x % 2 == parity
        u, v = y[group], x[group]
        ring = solid[u[:, None]+_RING[:, 0], v[:, None]+_RING[:, 1]]
        allow = _SIMPLE[ring @ (1 << np.arange(8))]
        proposed[u[~allow], v[~allow]] = alpha[u[~allow], v[~allow]]
        solid[u, v] = proposed[u, v] >= 128
    return proposed


def _repair_fringe(out, editable):
    a, rgb = out[..., 3], out[..., :3]
    low = (a > 0) & (a <= 48) & (cv2.erode(a, np.ones((3, 3), np.uint8)) == 0)
    if editable is not None:
        low &= editable
    y, x = np.nonzero(low)
    colors = rgb[y, x]
    extreme = (colors.max(1) <= 5) | (colors.min(1) >= 250)
    y, x = y[extreme], x[extreme]
    repaired = 0
    dy, dx = np.mgrid[-2:3, -2:3].reshape(2, -1)
    for start in range(0, len(y), 16384):
        u, v = y[start:start+16384], x[start:start+16384]
        iy, ix = u[:, None]+dy, v[:, None]+dx
        valid = (iy >= 0) & (iy < len(a)) & (ix >= 0) & (ix < a.shape[1])
        iy, ix = iy.clip(0, len(a)-1), ix.clip(0, a.shape[1]-1)
        ink = valid & (a[iy, ix] >= 128)
        count = ink.sum(1)
        palette = rgb[iy, ix].astype(np.int16)
        spread = np.where(ink[..., None], palette, 0).max(1) - np.where(
            ink[..., None], palette, 255).min(1)
        mean = (palette*ink[..., None]).sum(1) / np.maximum(count[:, None], 1)
        fix = (count >= 3) & (spread.max(1) <= 24) & (np.abs(mean-rgb[u, v]).max(1) >= 64)
        rgb[u[fix], v[fix]] = mean[fix].round()
        repaired += int(fix.sum())
    return len(y), repaired


def refine_layer_edges_topology_safe(rgba: np.ndarray, *, fit_coverage: bool = True,
                                     decontaminate: bool = True,
                                     max_area_drift: float = .005,
                                     editable: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Restrict proposals before checking topology and measuring committed drift."""
    out = rgba.copy()
    adjusted = candidates = repaired = 0
    drift = 0.
    if fit_coverage:
        a = rgba[..., 3]
        fit = _fit_edges(a, editable)
        mass = int(a.sum())
        area = np.count_nonzero(a >= 128)
        delta = max(abs(int(fit.sum())-mass)/max(mass, 1),
                    abs(np.count_nonzero(fit >= 128)-area)/max(area, 1))
        if delta <= max_area_drift:
            out[..., 3] = fit
            adjusted = int(np.count_nonzero(a != fit))
            drift = float(delta)
    if decontaminate:
        candidates, repaired = _repair_fringe(out, editable)
    return out, dict(coverage_adjusted=adjusted, fringe_candidates=candidates,
                     fringe_repaired=repaired, area_drift=drift)


def render_dual_backdrop_tile(rgba: np.ndarray, crop_box: tuple[int, int, int, int] | None = None,
                              *, scale: int = 4, dark_rgb: tuple[int, int, int] = (17, 21, 28),
                              checker_cell: int = 8) -> np.ndarray:
    """Crop in source coordinates. Checker cells are measured in output pixels."""
    if scale < 1 or checker_cell < 1:
        raise ValueError("Scale and checker size must be positive")
    if crop_box is not None:
        l, t, r, b = crop_box
        rgba = rgba[t:b, l:r]
    pixels = cv2.resize(rgba, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    h, w = pixels.shape[:2]
    y, x = np.ogrid[:h, :w]
    checker = 240 - 40*((x//checker_cell + y//checker_cell) % 2)
    alpha = pixels[..., 3:].astype(np.float32)/255
    color = pixels[..., :3]*alpha
    out = np.full((h, 2*w+2, 3), 128, np.uint8)
    out[:, :w] = np.rint(color + (1-alpha)*dark_rgb)
    out[:, w+2:] = np.rint(color + (1-alpha)*checker[..., None])
    return out


def summarize_edges(stats):
    totals = {k: sum(row[k] for row in stats.values())
              for k in ("coverage_adjusted", "fringe_candidates", "fringe_repaired")}
    return dict(totals, layers=stats, area_drift=max((r["area_drift"] for r in stats.values()), default=0.))
