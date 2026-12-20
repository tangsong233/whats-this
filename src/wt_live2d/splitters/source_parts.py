"""Rebuild visible pieces from the source and keep independent occluded artwork."""
import cv2
import numpy as np

from ..postprocess.edge_cleaner import (FINE_PARTS, _remove_specks, _speck_candidates,
                                        prune_isolated_specks,
                                        refine_layer_edges_topology_safe, solve_reference_matte,
                                        summarize_edges)
from ..postprocess.pixel_restorer import Layer


def _bounds(mask, extra=0):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    if not w:
        raise ValueError("Empty part mask")
    return np.s_[max(0, y-extra):y+h+extra, max(0, x-extra):x+w+extra]


def _grow(mask, n):
    return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2*n+1, 2*n+1))).astype(bool)


def _foreground(ref):
    return solve_reference_matte(ref)[0] > 0


def _key(layer):
    return layer.spec.id.partition("_")[2]


def _inside(key):
    return key.startswith(("mouth_teeth", "mouth_tongue", "mouth_cavity"))


def _nearest_colors(values, donors):
    """Index the nearest donor without materializing a full colour image."""
    distance, labels = cv2.distanceTransformWithLabels(
        (~donors).view(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    colors = np.empty((labels.max()+1, 3), values.dtype)
    colors[labels[donors]] = values[donors]
    return colors, labels, distance


def _extend(rgb, removed):
    if not removed.any() or removed.all():
        return rgb
    colors, labels, _ = _nearest_colors(rgb, ~removed)
    return cv2.GaussianBlur(colors[labels], (0, 0), max(1, min(rgb.shape[:2])/64))


def _imprint_score(a_rgb, b_rgb, mask, stride=2):
    from ..qa.pre_rig_audit import _gradient_corr

    corr, _ = _gradient_corr(a_rgb, b_rgb, mask, stride)
    return corr if corr is not None else 0.0


def _hair_shadow_ratio(imgs, dark_factor=0.88):
    fallback = np.full(3, dark_factor, np.float32)
    samples = [img.reshape(-1, 3) for img in imgs if img.size]
    if not samples:
        return fallback
    rgb = np.concatenate(samples)
    hsv = cv2.cvtColor(rgb[:, None], cv2.COLOR_RGB2HSV)[:, 0]
    hue, sat, value = hsv.astype(np.int16).T
    vivid = (sat > 25) & (value > 35)
    if np.count_nonzero(vivid) < 64:
        return fallback
    hist = np.bincount(hue[vivid], minlength=180)
    peak = sum(np.roll(hist, i) for i in range(-4, 5)).argmax()
    dist = abs(hue - peak)
    same = vivid & (np.minimum(dist, 180-dist) <= 12)
    if np.count_nonzero(same) < 64:
        return fallback
    lo, mid, light, hi = np.percentile(value[same], [10, 35, 50, 90])
    lit = np.median(rgb[same & (value >= light) & (value <= hi)], axis=0)
    shade = np.median(rgb[same & (value >= lo) & (value <= mid)], axis=0)
    if shade.max() >= .98*lit.max():
        return fallback
    return np.clip(shade / np.maximum(lit, 1), .25, 1.2).astype(np.float32)


def _lock_shadows(tile, hidden, masks, locks, src, fg, area, sigma, seen):
    tone = _hair_shadow_ratio(src[masks[key] & fg] for key in ("bangs_center", *locks)
                              if key in masks)
    for key in locks:
        mask = masks[key][area]
        ov = hidden & mask
        if np.count_nonzero(ov) < 64:
            continue
        box = _bounds(mask, 1)
        weight = mask[box].astype(np.float32)
        rgb = src[area][box] * weight[..., None]
        col = cv2.GaussianBlur(rgb, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
        mass = cv2.GaussianBlur(weight, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
        col = col[ov[box]] / np.maximum(mass[ov[box], None], 1e-6)
        back = cv2.cvtColor(tile[ov, :3][:, None], cv2.COLOR_RGB2HSV)[:, 0]
        lock = cv2.cvtColor(col.clip(0, 255).astype(np.uint8)[:, None], cv2.COLOR_RGB2HSV)[:, 0]
        saturated = np.minimum(back[:, 1], lock[:, 1]) > 25
        diff = abs(back[:, 0].astype(np.int16) - lock[:, 0])
        mismatch = saturated.any() and np.mean(np.minimum(diff, 180-diff)[saturated] > 18) >= .30
        if seen.any():
            visible = np.median(src[area][seen], axis=0)
            strand = np.median(col, axis=0)
            ab = _rgb_to_lab(np.uint8([visible, strand]))[:, 1:]
            mismatch |= np.linalg.norm(ab[0]-ab[1]) > 16
        if mismatch:
            tile[ov, :3] = np.clip(col * tone, 0, 255).astype(np.uint8)


def _rgb_to_lab(rgb_u8):
    shape = rgb_u8.shape
    rgb = np.ascontiguousarray(rgb_u8.reshape(-1, 1, 3), dtype=np.float32) / 255
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(shape)


def _hair_and_skin(lab, masks, face, fg, locks):
    skin = face & fg
    strands = np.zeros_like(fg)
    for key, mask in masks.items():
        if key.startswith(("iris_", "sclera_", "lash_", "brow_", "mouth_", "eye_")):
            skin &= ~mask
        if key in ("bangs_center", "hair_crown", *locks):
            strands |= mask
            skin &= ~mask
    if not skin.any():
        skin = face & fg
    _, top, _, height = cv2.boundingRect(face.view(np.uint8))
    head = np.arange(len(face))[:, None] < top + height
    samples = strands & fg & ~skin & head
    # A broad crown can include much of the backdrop or forehead. Prefer
    # the side locks when they are the only evidence distinct from skin.
    if locks and samples.any() and skin.any():
        center = np.median(lab[skin], axis=0)
        if np.linalg.norm(np.median(lab[samples], axis=0)-center) < 10:
            samples = np.logical_or.reduce([masks[k] for k in locks]) & fg & ~skin
    empty = np.zeros_like(fg)
    if not samples.any() or not skin.any():
        return empty, empty, False

    def prototype(pixels):
        center = np.median(pixels, axis=0)
        radius = np.median(np.linalg.norm(pixels-center, axis=1))
        return center, np.clip(1.6*radius, 18., 42.)

    hair, hr = prototype(lab[samples])
    flesh, sr = prototype(lab[skin])
    if np.linalg.norm(hair-flesh) < 10:
        return empty, empty, False
    values = lab[fg]
    dh = np.linalg.norm(values-hair, axis=1)
    ds = np.linalg.norm(values-flesh, axis=1)
    hair_like, skin_like = empty, empty.copy()
    hair_like[fg] = (dh <= hr) & (dh < ds)
    skin_like[fg] = (ds <= sr) & (ds < dh)
    # When chroma separates the two materials, retain shaded strands
    # without letting luminance alone classify sleeves or skin as hair.
    if np.linalg.norm(hair[1:]-flesh[1:]) > 10:
        ah = np.linalg.norm(values[:, 1:]-hair[1:], axis=1)
        ab = np.linalg.norm(values[:, 1:]-flesh[1:], axis=1)
        shade_radius = np.percentile(np.linalg.norm(lab[samples]-hair, axis=1), 80)
        hr = max(hr, min(42., 1.3*shade_radius))
        hair_like[fg] = (dh <= hr) & (dh < ds) & (ah < ab) & (ah <= 18)
        skin_like[fg] = (ds <= sr) & (ds < .35*dh) & (ab < ah)
    return hair_like, skin_like, True


def _clean_mask(tile):
    r, g, b = np.moveaxis(tile[..., :3].astype(np.int16), -1, 0)
    return (tile[..., 3] >= 160) & ~((g > r+10) & (g > b+15))


def _material(key, tile, clean, seen, lab):
    """Return the bounded Lab correction, or None for incompatible paint."""
    if np.count_nonzero(clean) < 64:
        return None
    core = clean & seen
    n = np.count_nonzero(core)
    zero = np.zeros(3, np.float32)
    if n < 128:
        return zero
    orig = _rgb_to_lab(tile[core, :3])
    ref = lab[core]
    delta = np.median(ref, axis=0) - np.median(orig, axis=0)
    if np.linalg.norm(delta[1:]) > 16 or np.linalg.norm(delta) > 32:
        return None
    if n < 256:
        return zero
    if key in ("face_base", "neck"):
        lit = ((ref[:, 0] >= max(np.median(ref[:, 0]), np.percentile(orig[:, 0], 25)-14)) &
               (orig[:, 0] >= np.percentile(orig[:, 0], 25)))
        if lit.sum() < 64 or np.median(ref[lit, 0]) < np.median(orig[lit, 0])-14:
            return zero
        delta = np.median(ref[lit], axis=0) - np.median(orig[lit], axis=0)
    limits = np.array([14, 8, 8], np.float32)
    return np.clip(delta, -limits, limits)


def _snap_boundary_ownership(owner, chosen, masks, lab, scale):
    width = min(4, 2*scale)
    moving = {"bangs_center", "side_hair_l", "side_hair_r", "hairpins",
              "hat", "outer_front", "waist_ribbon"}
    bases = {}
    for i, layer in enumerate(chosen, 1):
        key = _key(layer)
        if key not in {"face_base", "hair_crown", "neck", "torso_chest", "hair_back"}:
            continue
        seen = owner == i
        if not seen.any():
            continue
        box = _bounds(seen, width)
        tile = layer.rgba[box]
        clean = _clean_mask(tile)
        shift = _material(key, tile, clean, seen[box], lab[box])
        safe = seen[box] & ~_grow(~seen[box], width)
        mid = np.median(lab[box][safe], axis=0) if safe.any() else None
        bases[i] = layer, shift, mid

    for i, layer in reversed(list(enumerate(chosen, 1))):
        key = _key(layer)
        if key not in moving and not key.startswith(("lash_", "brow_")):
            continue
        front = owner == i
        if np.count_nonzero(front) < 8:
            continue
        box = _bounds(front, width)
        front = front[box]
        ids = owner[box]
        rim = _grow(front, width) & ~front
        candidates = np.zeros_like(front)
        nearest = None
        for j in np.unique(ids[rim]):
            if j not in bases:
                continue
            base, shift, mid = bases[j]
            if base.spec.z_index >= layer.spec.z_index:
                continue
            y, x = np.nonzero(rim & (ids == j))
            original = base.rgba[box][y, x]
            valid = _clean_mask(original) & (shift is not None)
            expected = np.zeros((len(x), 3), np.float32)
            if mid is not None:
                expected[:] = mid
            if valid.any():
                expected[valid] = _rgb_to_lab(original[valid, :3]) + shift
            if nearest is None:
                nearest = _nearest_colors(lab[box], front)
            colors, labels, _ = nearest
            sample = lab[box][y, x]
            db = np.linalg.norm(sample-expected, axis=1)
            df = np.linalg.norm(sample-colors[labels[y, x]], axis=1)
            candidates[y, x] = (valid | (mid is not None)) & (db > 18) & (df < .65*db)
        if candidates.any():
            connected = front.copy()
            kernel = np.ones((3, 3), np.uint8)
            for _ in range(width):
                adjacent = cv2.dilate(connected.view(np.uint8), kernel)
                connected |= candidates & adjacent.astype(bool)
            ids[connected] = i
            masks[key][box] |= connected


def _synthesize_hidden_underlayer(key, tile, source, lab, seen, hidden, scale,
                                  hair_like, skin_like, accessories):
    clean = _clean_mask(tile)
    shift = _material(key, tile, clean, seen, lab)
    if key == "hair_crown":
        clean &= ~accessories
    if shift is not None and clean.any():
        rgb = tile[..., :3].copy()
        # A fine stride can miss low-contrast copies (insufficient gradient
        # energy). Also check the coarser sampling used by the pair audit.
        stride = max(2, scale)
        steps = tuple(dict.fromkeys((stride, max(stride, 4))))
        ghost = any(_imprint_score(source, rgb, hidden & clean, step) > .65
                    for step in steps)
        if not ghost and shift.any():
            aligned = _rgb_to_lab(rgb[clean]) + shift
            aligned[:, 0] = aligned[:, 0].clip(0, 100)
            corrected = cv2.cvtColor(aligned[:, None], cv2.COLOR_LAB2RGB)
            rgb[clean] = np.rint(corrected[:, 0]*255).clip(0, 255).astype(np.uint8)
        if (ghost and not clean.all()) or (hidden & ~clean).any():
            # Keep cut edges out of the donors, and out of the blur for imprints.
            r = max(2, 2 * scale)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
            interior = cv2.erode(clean.view(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                                 borderValue=0).astype(bool)
            if np.count_nonzero(interior) < 64:
                interior = clean
            fill = ~interior if ghost else ~clean
            rgb[fill] = _extend(rgb, ~interior)[fill]
        if ghost:
            rgb = cv2.GaussianBlur(rgb, (0, 0), max(6., scale*8.))
            if key == "hair_crown":
                rgb = (rgb*.96).astype(np.uint8)
        else:
            # Extension can supply missing samples, and unrelated occlusions
            # can dilute a strong local imprint in the whole hidden region.
            if any(_imprint_score(source, rgb, hidden, step) > .65 for step in steps):
                imprinted = hidden
            else:
                imprinted = np.zeros_like(hidden)
                count, labels, stats, _ = cv2.connectedComponentsWithStats(
                    hidden.view(np.uint8), connectivity=8)
                for label in range(1, count):
                    if stats[label, cv2.CC_STAT_AREA] < 256:
                        continue
                    comp = labels == label
                    if any(_imprint_score(source, rgb, comp, step) > .65 for step in steps):
                        imprinted |= comp
            if imprinted.any():
                soft = cv2.GaussianBlur(rgb, (0, 0), max(6., scale*8.))
                rgb[imprinted] = soft[imprinted]
        return rgb

    donors = seen
    if key == "hair_back" and hair_like.any():
        light = lab[..., 0]
        chroma = lab[hair_like, 1:]
        center = np.median(chroma, axis=0)
        distance = np.linalg.norm(chroma-center, axis=1)
        donors = hair_like.copy()
        donors[hair_like] = distance <= np.percentile(distance, 65)
        donors &= light <= np.percentile(light[donors], 55)
    elif key == "hair_crown":
        donors = (seen | hair_like) & ~accessories
    elif key == "face_base" and (seen & skin_like).any():
        donors = seen & skin_like
    if not donors.any():
        # No usable layer colour. Avoid copying sharp foreground details.
        return cv2.GaussianBlur(source, (0, 0), max(6., scale*8.))
    rgb = _extend(source, ~donors)
    if key == "hair_back":
        rgb = cv2.GaussianBlur(rgb, (0, 0), max(6., 8.*scale), sigmaY=max(18., 24.*scale))
        shade = np.linspace(.92, .98, len(rgb), dtype=np.float32)
        rgb = (rgb*shade[:, None, None]).astype(np.uint8)
    return rgb


def _feather_hidden(tile, source, seen, replacement, write, distance, scale):
    """Blend nearby visible tones without dragging high-contrast ink under the seam."""
    edge = write & (distance < 3*scale)
    if edge.any() and seen.any():
        colors, labels, reach = _nearest_colors(source, seen)
        # A gap can be far from this layer's visible domain.
        edge &= reach <= 3*scale
        if edge.any():
            donor_rgb = colors[labels[edge]]
            seam_diff = np.linalg.norm(_rgb_to_lab(donor_rgb) - _rgb_to_lab(replacement[edge]), axis=1)
            soft = seam_diff <= 16.0
            edge[edge] = soft
            weight = distance[edge, None] / (3*scale)
            tile[edge, :3] = np.rint(donor_rgb[soft]*(1-weight) + replacement[edge]*weight)
            write &= ~edge
    tile[write, :3] = replacement[write]


def _background_pockets(chosen, ref, fg, bg):
    union_split = np.zeros_like(fg)
    for layer in chosen:
        if not _inside(_key(layer)):
            union_split |= layer.rgba[..., 3] >= 112
    bg = np.asarray(bg, dtype=np.int16)
    near_bg = fg & (np.abs(ref[..., :3].astype(np.int16) - bg).max(axis=2) <= 16)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(near_bg.astype(np.uint8), connectivity=4)
    areas = stats[:, cv2.CC_STAT_AREA]
    covered = np.bincount(labels[near_bg & union_split], minlength=n)
    keep = ((areas >= 16) | ((areas >= 4) & (covered == 0))) & (covered * 4 <= areas)
    keep &= areas <= .05 * max(1, int(fg.sum()))
    keep[0] = False
    return keep[labels], int(keep.sum()), int(areas[keep].sum())


def _fill_pinholes(mask, allowed, max_area):
    """Fill only whole enclosed components in place."""
    if not mask.any():
        return
    box = _bounds(mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (~mask[box]).astype(np.uint8), connectivity=4)
    fill = stats[:, cv2.CC_STAT_AREA] <= max_area
    fill[0] = False
    fill[labels[[0, -1], :]] = False
    fill[labels[:, [0, -1]]] = False
    fill[labels[~allowed[box]]] = False
    mask[box] |= fill[labels]


def _reassign_specks(owner, index, mask):
    candidates = _speck_candidates(owner == index, 80, .002, 4000)
    count = pixels = 0
    if candidates is None:
        return count, pixels
    roi, labels, stats, remove = candidates
    for label in np.flatnonzero(remove):
        x, y, w, h, size = map(int, stats[label])
        island = labels[y:y+h, x:x+w] == label
        x += roi[1].start
        y += roi[0].start
        # Include neighbours outside the bounding box of the original layer.
        top, left = max(0, y-1), max(0, x-1)
        patch = owner[top:y+h+1, left:x+w+1]
        local = np.zeros(patch.shape, np.uint8)
        local[y-top:y-top+h, x-left:x-left+w] = island
        ring = cv2.dilate(local, np.ones((3, 3), np.uint8)).astype(bool)
        neighbours = patch[ring & (patch != 0) & (patch != index)]
        if neighbours.size:
            target = int(np.bincount(neighbours).argmax())
            # A higher layer can expose a small window into a continuous mask.
            if target > index and np.any(mask[top:y+h+1, left:x+w+1][ring & ~local.astype(bool)]):
                continue
            owner[y:y+h, x:x+w][island] = target
            mask[y:y+h, x:x+w][island] = False
            count += 1
            pixels += size
    return count, pixels


def rebuild_parts(layers, ref):
    from ..rigging.roles import classification

    keys = [_key(l) for l in layers]
    effects = {"shadow_skirt", "shadow_cape", "shadow_neck", "shadow_bangs",
               "eye_hl_l", "eye_hl_r", "hair_hl", "blush"}
    if len(set(keys)) != len(keys) or len({l.spec.name for l in layers}) != len(keys):
        raise ValueError("Duplicate reconstruction keys or PSD names")
    for key, layer in zip(keys, layers):
        spec = layer.spec
        if (not spec.visible or spec.alternative or spec.restore_policy == "keep"
                or spec.opacity != 1 or (spec.blend_mode != "normal" and key not in effects)
                or not (classification(spec.id) or key in effects or key in {"crease_l", "crease_r"})):
            raise ValueError(f"Unsupported or protected layer {spec.id}. Use original layer workflow.")
    parts = {_key(l): l for l in layers if l.spec.visible and not l.spec.alternative
             and l.spec.opacity == 1 and l.spec.blend_mode == "normal"}
    required = {"face_base", "iris_l", "iris_r", "sclera_l", "sclera_r",
                "mouth_upper_lip", "mouth_lower_lip", "mouth_cavity", "hair_back"}
    missing = sorted(k for k in required if k not in parts or not np.any(parts[k].rgba[..., 3] >= 128))
    if missing:
        raise ValueError("Source reconstruction missing masks: " + ", ".join(missing))
    matte, src, meta = solve_reference_matte(ref)
    fg = matte > 0
    face = parts["face_base"].rgba[..., 3] >= 128
    roi = _bounds(face)
    scale = max(1, round(face[roi].shape[1] / 200))
    # Pupil and catchlights move with the painted iris. A second generated pupil
    # often covers the entire iris. Shadows and highlights are already in the source.
    skip = {"pupil_l", "pupil_r", "crease_l", "crease_r"}
    if "mouth_cavity" in parts:
        # Avoid stacking three independent, full-width sets of teeth/tongue over the opening.
        skip.update(("mouth_teeth_upper", "mouth_teeth_lower", "mouth_tongue"))
    chosen = [l for l in layers if parts.get(_key(l)) is l and _key(l) not in skip]
    pocket_count = pocket_pixels = 0
    if meta.get("mode") == "light_backdrop" and meta.get("bg_rgb") is not None:
        pockets, pocket_count, pocket_pixels = _background_pockets(chosen, ref, fg, meta["bg_rgb"])
        if pockets.any():
            matte, src, meta = solve_reference_matte(ref, extra_bg=pockets)
            fg = matte > 0
        del pockets
    masks = {}
    for l in chosen:
        key = _key(l)
        if _inside(key):
            continue
        a = l.rgba[..., 3]
        mask = a >= 112
        if key.startswith(("iris_", "sclera_", "lash_", "brow_", "mouth_", "nose")):
            if not mask.any():
                continue
            area = _bounds(mask, scale*5)
            local = mask[area]
            if key.startswith(("iris_", "sclera_")):
                local = _grow(local, scale*2)
            elif key.startswith("mouth_"):
                local = _grow(local, scale)
            elif key.startswith("lash_"):
                # Only retain line art close to the predicted outline.
                local = _grow(local, scale) & (src[area].min(2) < 155)
            elif key.startswith("brow_"):
                # Soft brows sit higher in luminance than dark lashes; keep continuous strokes.
                local = _grow(local, scale) & (src[area].min(2) < 188)
            mask[area] = local
        masks[key] = mask & fg
    x0, y0, fw, fh = cv2.boundingRect(face.astype(np.uint8))
    yy, xx = np.ogrid[:fg.shape[0], :fg.shape[1]]
    # Compatibility telemetry only. The result never drives reconstruction.
    blue = src[..., 2].astype(np.int16) - src[..., 0]
    cool = (blue > 8) & (src[..., 2] > 93)
    locks = [k for k in ("side_hair_l", "side_hair_r") if k in masks]
    cool_hair = len(locks) == 2 and all(np.count_nonzero(cool & masks[k]) > .45*masks[k].sum()
                                        for k in locks)
    lab = _rgb_to_lab(src)
    hair_like, skin_like, distinct = _hair_and_skin(lab, masks, face, fg, locks)
    del blue, cool
    if distinct:
        for k in (*locks, "temple_l", "temple_r"):
            if k in masks:
                masks[k] &= ((yy < y0+fh) & (~face | ~skin_like)) | hair_like
        # Merge the duplicate temple generators into the side locks.
        for side in ("l", "r"):
            k = "temple_"+side
            if k in masks and "side_hair_"+side in locks:
                masks["side_hair_"+side] |= masks.pop(k)
        # Reclaim strands crossing the forehead near each lock.
        fringe = (yy < y0 + .43*fh) & face & hair_like
        for side, half in (("l", xx < x0+fw*.5), ("r", xx >= x0+fw*.5)):
            k = "side_hair_"+side
            if k not in locks:
                continue
            masks[k] |= fringe & half & _grow(masks[k], scale*6)
        for k in (*locks, "hair_crown", "bangs_center"):
            if k in masks:
                masks[k] &= ~(face & skin_like)
        # Retain the lower tips of the fringe as it crosses the forehead.
        if "bangs_center" in masks:
            bang = masks["bangs_center"]
            tips = _grow(bang, 5*scale) & face & (yy < y0+.51*fh)
            masks["bangs_center"] |= tips & hair_like
        # Keep ear skin off moving locks, but don't cut an ear-shaped seam
        # through continuous hair where the split masks overlap.
        for ek in ("ear_l", "ear_r"):
            if ek in masks:
                for lk in locks:
                    masks[lk] &= ~(masks[ek] & ~hair_like)
        # Keep eyebrow lines on the skin plane, behind the painted fringe.
        for side in ("l", "r"):
            k = "brow_"+side
            if k in masks:
                masks[k] &= face & ~hair_like
        # Continue the buried cheek contour under the moving side locks.
        edge = np.zeros_like(fg, np.uint8)
        cv2.ellipse(edge, (x0+fw//2, y0+int(.53*fh)), (int(.48*fw), int(.39*fh)),
                    0, 0, 360, 1, -1)
        cheek = edge.astype(bool) & fg
    # Cede sleeves from outer_front to the arm layers so sleeves deform as one piece,
    # while keeping a narrow shoulder-seam overlap on outer_front and dropping sleeve-edge slivers.
    arm_keys = [k for k in ("arm_l_upper", "arm_r_upper", "arm_l_forearm", "arm_r_forearm") if k in masks]
    if "outer_front" in masks and arm_keys:
        arm_union = np.zeros_like(fg)
        for ak in arm_keys:
            arm_union |= masks[ak]
        torso_only = masks["outer_front"] & ~_grow(arm_union, 2*scale)
        n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(torso_only.astype(np.uint8))
        if n_c > 1:
            keep_c = st_c[:, 4] >= max(500, torso_only.sum() // 50)
            keep_c[0] = False
            torso_only = keep_c[lbl_c]
        if torso_only.any():
            shoulder_lap = _grow(torso_only, 4*scale)
            masks["outer_front"] = torso_only | (masks["outer_front"] & shoulder_lap)
    front_hair_backing = None
    if distinct and "hair_crown" in masks:
        front_hair_backing = masks["hair_crown"].copy()
        for fk in ("bangs_center", *locks, "hairpins"):
            if fk in masks:
                front_hair_backing |= masks[fk]
        front_hair_backing &= (yy < y0 + .45*fh) & fg
    # Remove duplicate back accessories only when a foreground copy covers them.
    if "back_acc" in masks and "hat" in masks:
        mask = masks["back_acc"]
        if mask.any() and np.count_nonzero(mask & masks["hat"]) > .90 * mask.sum():
            masks.pop("back_acc")
    # An intervening neck plane must not lift the shirt through the
    # neckline. Carry the visible collar on the overlying garment.
    if {"torso_chest", "neck", "outer_front"} <= masks.keys():
        chest, neck, outer = (parts[k].spec.z_index for k in
                              ("torso_chest", "neck", "outer_front"))
        if chest < neck < outer:
            overlap = masks["neck"] & masks["torso_chest"] & ~masks["outer_front"]
            shirt = parts["torso_chest"].rgba[overlap]
            skin = parts["neck"].rgba[overlap]
            clean = _clean_mask(shirt) & _clean_mask(skin)
            if clean.sum() >= 64:
                sample = lab[overlap][clean]
                shirt_error = np.linalg.norm(_rgb_to_lab(shirt[clean, :3])-sample, axis=1)
                skin_error = np.linalg.norm(_rgb_to_lab(skin[clean, :3])-sample, axis=1)
                if np.median(skin_error) > 18 and np.median(shirt_error) < .65*np.median(skin_error):
                    masks["outer_front"] |= overlap
    # Release stray claims before filling gaps so nearby artwork can reclaim them.
    speck_components = speck_pixels = 0
    for key, mask in masks.items():
        if not key.startswith(FINE_PARTS):
            removed = _remove_specks(mask, mask, 80, .002, 4000)
            speck_components += removed["removed_components"]
            speck_pixels += removed["removed_pixels"]
    owner = np.zeros(fg.shape, np.int32)
    for i, layer in enumerate(chosen, 1):
        key = _key(layer)
        if key in masks:
            owner[masks[key]] = i
    holes = fg & (owner == 0)
    if not owner.any() or holes.sum() > .30 * fg.sum():
        raise ValueError("Insufficient source coverage for reliable reconstruction")
    if holes.any():
        # Expand local seams into the nearest piece. Long uncovered hair belongs
        # on the back plane rather than being welded to a moving sleeve.
        dist, labels = cv2.distanceTransformWithLabels((owner == 0).astype(np.uint8),
                                                       cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(labels.max()+1, np.int32)
        lut[labels[owner > 0]] = owner[owner > 0]
        gap_hair = hair_like & (yy < y0 + 4*fh)
        near = holes & (~gap_hair | (dist <= np.where(yy > y0+fh, 2, 5)*scale))
        owner[near] = lut[labels[near]]
        for i, l in enumerate(chosen, 1):
            k = _key(l)
            if k == "hair_back":
                owner[holes & ~near] = i
        del labels, dist, lut
    if distinct:
        back_index = next(i for i, l in enumerate(chosen, 1) if _key(l) == "hair_back")
        for i, l in enumerate(chosen, 1):
            if _key(l) in locks:
                owner[(owner == i) & (yy > y0+fh) & ~hair_like] = back_index
    for i, layer in enumerate(chosen, 1):
        key = _key(layer)
        if key in masks and not key.startswith(FINE_PARTS):
            count, pixels = _reassign_specks(owner, i, masks[key])
            speck_components += count
            speck_pixels += pixels
    _snap_boundary_ownership(owner, chosen, masks, lab, scale)
    # Fractional silhouette pixels cannot support an opaque underlayer.
    # Return tiny disconnected edge remnants to their adjacent moving lock.
    if distinct and locks:
        backing_mask = masks["hair_back"] & (matte == 255)
        count, pixels = _reassign_specks(owner, back_index, backing_mask)
        speck_components += count
        speck_pixels += pixels
    result = []
    edge_stats = {}
    backing = np.zeros_like(fg)
    protect_ink = np.zeros_like(fg)
    replacements = {}
    semi_layers = 0
    for i, layer in enumerate(chosen, 1):
        k = _key(layer)
        img = layer.rgba
        if _inside(k):
            # Only the central opening should move. Cut out stray chroma-key residue.
            alpha = img[..., 3]
            valid = alpha >= 160
            if not valid.any():
                valid = alpha >= 110
            if not valid.any():
                continue
            box = _bounds(valid)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(valid[box].astype(np.uint8))
            main = np.argmax(stats[1:, 4]) + 1
            keep = labels == main
            alpha[:] = 0
            alpha[box] = np.where(keep, 255, 0)
            rgb_box = img[box][..., :3]
            # Remove olive/green chroma-key halo on the mouth opening rim.
            green_rim = keep & (rgb_box[..., 1] > rgb_box[..., 0])
            if green_rim.any():
                rgb_box[green_rim, 1] = rgb_box[green_rim, 0]
            # Keep the editable interior for the opening rig. It is not neutral artwork.
            result.append(Layer(layer.spec.model_copy(update={"visible": False}), img))
            continue
        if k not in masks or (not masks[k].any() and not (owner == i).any()):
            continue
        visible = owner == i
        occupied = masks[k] | visible
        if k == "hair_back":
            # Bridge behind the neck using a fan that stays inside the source silhouette.
            x0, y0, fw, fh = cv2.boundingRect(face.astype(np.uint8))
            bridge = np.zeros_like(fg, np.uint8)
            cv2.ellipse(bridge, (x0+fw//2, y0+int(.78*fh)), (int(.66*fw), int(.71*fh)),
                        0, 0, 360, 1, -1)
            occupied |= bridge.astype(bool) & fg
            if distinct:
                occupied &= (yy > y0-.19*fh) | visible
                # Extend each long lock inward behind the sleeve. Only fill
                # occluded pixels inside the silhouette, never across open air.
                long_lock = (yy > y0+1.75*fh) & (yy < y0+3.40*fh) & hair_like
                reach = max(1, int(.24*fw))
                for side in (-1, 1):
                    band = (xx-x0-fw/2)*side > .67*fw
                    lock = (long_lock & band).astype(np.uint8)
                    anchor = 0 if side == 1 else reach
                    under = cv2.dilate(lock, np.ones((1, reach+1), np.uint8), anchor=(anchor, 0))
                    occupied |= under.astype(bool) & band & fg
                    # Join narrow splits between the long outer strand and its
                    # backing above the curled free ends, keeping tips airy and shelf-free.
                    span = max(1, int(.08*fw))
                    joined = cv2.morphologyEx(lock, cv2.MORPH_CLOSE,
                                              np.ones((1, span*2+1), np.uint8))
                    occupied |= joined.astype(bool) & (yy < y0+2.72*fh) & band
                # Smoothly bridge upper back hair down behind the shoulders/upper torso
                # to the lower long locks without a neck pinch or sharp shoulder ledge.
                y_upper = max(0, int(y0 + 1.15*fh))
                y_waist = min(fg.shape[0], int(y0 + 2.25*fh))
                cx = x0 + fw / 2.0
                inner_limit = int(y0 + 3.10*fh)
                inner_vis = (visible & (yy >= y_upper) & (yy < inner_limit)
                             & (np.abs(xx - cx) <= 1.35*fw))
                inner_rows = np.flatnonzero(inner_vis.any(axis=1))
                if inner_rows.size:
                    inner_bottom = int(inner_rows[-1])
                    end = min(inner_limit, inner_bottom + max(16, int(.12*fh)))
                    y_waist = min(fg.shape[0], max(y_waist, end))
                sample_end = min(fg.shape[0], max(int(y0 + 2.60*fh), y_waist))
                lo_band = long_lock & (yy < sample_end)
                lo_rows = np.flatnonzero(lo_band.any(axis=1))
                if lo_rows.size or inner_rows.size:
                    # Anchor tightly at neck width so shoulder corners stay tucked on head tilt.
                    up_l, up_r = int(x0 - .22*fw), int(x0 + 1.22*fw)
                    ly_pts, lx_pts = [y_upper], [up_l]
                    ry_pts, rx_pts = [y_upper], [up_r]
                    start = int(lo_rows[0]) if lo_rows.size else sample_end
                    for row in range(start, sample_end, 4*scale):
                        xs = np.flatnonzero(lo_band[row])
                        lxs, rxs = xs[xs < cx], xs[xs >= cx]
                        if lxs.size >= max(4, 2*scale):
                            ly_pts.append(row)
                            lx_pts.append(int(lxs[0]))
                        if rxs.size >= max(4, 2*scale):
                            ry_pts.append(row)
                            rx_pts.append(int(rxs[-1]))
                    if inner_rows.size or (len(ly_pts) >= 2 and len(ry_pts) >= 2):
                        ys_b = np.arange(y_upper, y_waist)
                        l_env = np.minimum.accumulate(np.interp(ys_b, ly_pts, lx_pts))
                        r_env = np.maximum.accumulate(np.interp(ys_b, ry_pts, rx_pts))
                        # Interpolate out to thin inner strands even between sampled rows.
                        if inner_rows.size:
                            rows = inner_vis[inner_rows]
                            left = rows.argmax(axis=1)
                            right = fg.shape[1] - 1 - rows[:, ::-1].argmax(axis=1)
                            anchors = np.r_[y_upper, inner_rows]
                            l_env = np.minimum(l_env, np.interp(ys_b, anchors, np.r_[up_l, left]))
                            r_env = np.maximum(r_env, np.interp(ys_b, anchors, np.r_[up_r, right]))
                        cols = np.arange(fg.shape[1])[None, :]
                        span_mask = (cols >= l_env[:, None]) & (cols <= r_env[:, None])
                        occupied[y_upper:y_waist] |= span_mask & fg[y_upper:y_waist]
        if k.startswith("leg_") and ("skirt_front" in masks or "skirt_inner" in masks):
            # Extend thighs slightly upward behind the opaque skirt so body lean/lift
            # never opens a transparent gap under the skirt hem.
            up = max(1, int(.18*fh))
            tuck = cv2.dilate(occupied.astype(np.uint8), np.ones((up+1, 1), np.uint8), anchor=(0, up))
            occupied |= tuck.astype(bool) & fg
        if distinct and k == "hair_crown" and front_hair_backing is not None:
            occupied |= front_hair_backing
        if distinct and k in locks and "hairpins" in masks:
            pin_near = masks["hairpins"] & _grow(occupied, 4*scale)
            occupied |= pin_near
        if distinct and k == "face_base":
            occupied |= cheek
        # Occlusion is meaningful only behind solid source pixels. A second
        # backing under the silhouette would compound its fractional opacity.
        occupied &= visible | (matte == 255)
        if k == "hair_crown":
            _fill_pinholes(occupied, matte == 255, max(250, 80 * scale * scale))
        elif k == "hair_back":
            _fill_pinholes(occupied, matte == 255, max(400, 120 * scale * scale))
        elif k in ("bangs_center", "side_hair_l", "side_hair_r"):
            allowed = ~face | hair_like
            _fill_pinholes(occupied, (matte == 255) & allowed, max(64, 16 * scale * scale))
        if not occupied.any():
            continue
        area = _bounds(occupied, 8)
        orig_tile = img[area]
        original = orig_tile[..., 3]
        layer.rgba = np.zeros_like(img)
        tile, seen = layer.rgba[area], visible[area]
        local = occupied[area]
        rim = _grow(local, 2) & _grow(~local, 2)
        # High-contrast ink is already antialiased in the flattened source.
        # A second alpha ramp would require a duplicate stroke underneath
        # to keep the neutral composite exact.
        editable = rim & backing[area] & seen & ~protect_ink[area]
        transition = editable & (original > 0) & (original < 255)
        hidden = local & ~seen
        tile[hidden, 3] = 255
        tile[seen, 3] = matte[area][seen]
        tile[transition, 3] = original[transition]
        tile[local, :3] = src[area][local]
        if hidden.any():
            source = src[area]
            if k.startswith("sclera_") and seen.any():
                replacement = np.median(source[seen], axis=0).astype(np.uint8)
                replacement = np.broadcast_to(replacement, source.shape)
            elif k.startswith(FINE_PARTS) and not k.startswith("ear_"):
                replacement = _extend(source, ~seen)
            else:
                accessories = np.zeros_like(hidden)
                if k == "hair_crown":
                    for ak in ("hairpins", "hat"):
                        if ak in masks:
                            accessories |= masks[ak][area]
                    accessories = _grow(accessories, 3*scale)
                replacement = _synthesize_hidden_underlayer(
                    k, orig_tile, source, lab[area], seen, hidden, scale,
                    hair_like[area], skin_like[area], accessories)
                if k == "hair_back" and locks:
                    _lock_shadows(replacement, hidden, masks, locks, src, fg, area, scale*4., seen)
            replacements[k] = area, hidden, replacement, seen.copy()
            contrast = np.linalg.norm(_rgb_to_lab(replacement[hidden])-lab[area][hidden], axis=1)
            protect_ink[area][hidden] |= contrast > 6
        # Keep the reference contour and all hidden overlap immutable.
        refined, info = refine_layer_edges_topology_safe(tile, editable=editable)
        tile[:] = refined
        if not k.startswith(FINE_PARTS):
            cleaned, removed = prune_isolated_specks(
                tile, min_area=64, max_rel_area=.001, alpha_threshold=16, min_main_area=4000,
                protected=seen & ~backing[area])
            tile[:] = cleaned
            del cleaned
            speck_components += removed["removed_components"]
            speck_pixels += removed["removed_pixels"]
        edge_stats[layer.spec.id] = info
        backing[area] |= tile[..., 3] == 255
        semi_layers += int(np.any((tile[..., 3] > 0) & (tile[..., 3] < 255)))
        result.append(layer)
    if not any(_key(l) == "mouth_cavity" for l in result):
        raise ValueError("Missing usable mouth interior")
    result.sort(key=lambda l: l.spec.z_index)
    # A nominally hidden donor can still show through an antialiased edge.
    # Commit new fills only behind opaque pixels of the final, refined stack.
    covered = np.zeros_like(fg)
    for layer in reversed(result):
        if not layer.spec.visible:
            continue
        patch = replacements.pop(_key(layer), None)
        if patch is not None:
            area, hidden, replacement, seen = patch
            tile = layer.rgba[area]
            write = hidden & covered[area] & (tile[..., 3] > 0)
            distance = cv2.distanceTransform(covered[area].view(np.uint8), cv2.DIST_L2, 5)
            _feather_hidden(tile, src[area], seen, replacement, write, distance, scale)
        covered |= layer.rgba[..., 3] == 255
    return result, {
        "semi_alpha_layers": semi_layers,
        "edge_defringe": dict(summarize_edges(edge_stats), reference=meta, semi_alpha_layers=semi_layers,
                              specks_removed_components=speck_components,
                              specks_removed_pixels=speck_pixels),
        "version": 1, "neutral_hidden": ["mouth_cavity"],
        "enclosed_bg_pockets": pocket_count, "enclosed_bg_pixels": pocket_pixels,
        "cool_hair": bool(cool_hair),
        "input_layers": len(layers), "output_layers": len(result),
        "reassigned_pixels": int(holes.sum()), "foreground_pixels": int(fg.sum()),
        "retired": [l.spec.id for l in layers if l.spec.id not in {r.spec.id for r in result}],
    }
