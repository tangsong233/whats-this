"""Measure independent PNG frames or a row-major pose grid."""

import base64
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..schema.qa import PoseMetric, QAConfig, QAReport


SOFT_GATE_PREFIXES = ("neutral_mae", "border_clip", "region_drift", "bilateral_asymmetry", "stray_specks")
HARD_GATE_PREFIXES = ("unreadable_png", "blank_opaque_frame", "alpha_ratio", "interior_hole",
                      "motion_hole_tear", "missing_neutral", "insufficient_motion", "export_error",
                      "no_renders")


def classify_gate(failure_message: str) -> tuple[str, bool]:
    message = failure_message.lower().strip()
    words = message.split()
    if len(words) >= 3 and words[0] == "neutral" and words[2].rstrip(":") == "drift":
        return "region_drift_" + words[1], True
    key = "_".join(words).split(":", 1)[0]
    if key.startswith("region_drift_"):
        return key, True
    if key.startswith("insufficient_") and "motion" in key:
        return "insufficient_motion", False
    if key.startswith("no_pose_renders"):
        return "no_renders", False
    for code in HARD_GATE_PREFIXES + SOFT_GATE_PREFIXES:
        if key == code or key.startswith(code + "_"):
            return code, code in SOFT_GATE_PREFIXES
    return key, False


def apply_soft_gate_bypasses(metrics: list[PoseMetric], cfg: QAConfig) -> list[str]:
    prefixes = tuple(p for p in cfg.bypass_gates if p.strip())
    if not prefixes or not (cfg.bypass_reason or "").strip():
        return []
    for metric in metrics:
        remaining = []
        for failure in metric.failures:
            code, soft = classify_gate(failure)
            if soft and code.startswith(prefixes):
                metric.bypassed_gates.append(failure)
            else:
                remaining.append(failure)
        metric.failures = remaining
        metric.passed = not remaining
    return list(dict.fromkeys(f for metric in metrics for f in metric.bypassed_gates))


def _frames(paths, count, columns):
    if columns < 1:
        raise ValueError("columns must be positive")
    cells = count if len(paths) == 1 and count > 1 else 1
    rows = (cells + columns - 1) // columns
    for path in paths:
        try:
            with Image.open(path, formats=["PNG"]) as source:
                frame = source.convert("RGBA")
            if cells > 1 and (frame.width < columns or frame.height < rows):
                raise ValueError("pose grid smaller than layout")
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            for _ in range(cells):
                yield path, None, f"Unreadable PNG: {exc}"
            continue
        if cells == 1:
            yield path, frame, None
            continue
        w, h = frame.size
        for i in range(cells):
            y, x = divmod(i, columns)
            yield path, frame.crop((x*w//columns, y*h//rows,
                                    (x+1)*w//columns, (y+1)*h//rows)), None


def _neutral_error(frame, reference):
    def white(image):
        return np.asarray(Image.alpha_composite(
            Image.new("RGBA", frame.size, "white"), image), dtype=np.float32)[:, :, :3]

    ref = reference.resize(frame.size, Image.Resampling.LANCZOS)
    union = (np.asarray(frame)[:, :, 3] > 16) | (np.asarray(ref)[:, :, 3] > 16)
    diff = np.abs(white(frame) - white(ref))
    return float(diff[union].mean()) if union.any() else 0.0


def _reference_content(reference):
    """Artwork pixels: alpha when the reference has transparency, else non-white.

    An opaque illustration only ever carries alpha for its canvas (the whole
    rectangle, or a rectangle inside a transparent motion margin).  Alpha then
    says nothing about where the artwork is, so the light background painted
    inside that rectangle is not artwork: fall back to the non-white mask.
    """
    pixels = np.asarray(reference.convert("RGBA"))
    alpha = pixels[..., 3]
    opaque = alpha > 16
    light = pixels[..., :3].min(axis=2) < 245
    if not opaque.any():
        return np.zeros(alpha.shape, dtype=bool)
    if opaque.mean() > 0.99:
        return light
    rows = np.flatnonzero(opaque.any(axis=1))
    cols = np.flatnonzero(opaque.any(axis=0))
    footprint = opaque[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    if footprint.mean() > 0.99:  # alpha only bounds the canvas
        return light & opaque
    return opaque


def measure_stray_specks(rgba: np.ndarray, *, alpha_threshold: int = 16,
                         max_speck_area: int = 12) -> tuple[int, int]:
    mask = (rgba[..., 3] > alpha_threshold).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if n <= 2 or areas.max() < 200:
        return 0, 0
    small = areas <= max_speck_area
    small[areas.argmax()] = False
    return int(small.sum()), int(areas[small].sum())


def _interior_components(background):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(background.astype(np.uint8))
    interior = np.ones(count, dtype=bool)
    interior[0] = False
    interior[labels[[0, -1], :]] = False
    interior[labels[:, [0, -1]]] = False
    return labels, stats, interior


def _reference_cavities(content):
    labels, stats, interior = _interior_components(~content)
    h, w = content.shape
    radius = max(12, min(48, min(w, h) // 24))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    cavities = []
    for index in np.flatnonzero(interior):
        x, y, width, height, area = map(int, stats[index])
        roi = np.s_[max(0, y-radius):y+height+radius, max(0, x-radius):x+width+radius]
        near = cv2.dilate((labels[roi] == index).view(np.uint8), kernel)
        cavities.append((roi, near.astype(bool), area))
    return cavities


def _motion_holes(labels, stats, interior, cavities):
    # Each reference cavity joins all the frame components in its reach.
    # Track a signed area per cluster so splits and merges spend each credit once.
    balance = stats[:, cv2.CC_STAT_AREA].astype(np.int64)
    parent = np.arange(len(balance))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for roi, near, area in cavities:
        hits = np.unique(labels[roi][near])
        hits = hits[interior[hits]]
        if not hits.size:
            continue
        group = root(hits[0])
        balance[group] -= area
        for hit in hits[1:]:
            other = root(hit)
            if other != group:
                parent[other] = group
                balance[group] += balance[other]
                balance[other] = 0
    return int(np.maximum(balance[interior], 0).sum())


def _measure(metric, frame, cfg, content=None, cavities=None):
    pixels = np.asarray(frame)
    alpha = pixels[:, :, 3]
    fg = alpha > 16
    metric.width, metric.height = frame.size
    metric.alpha_ratio = float(fg.mean())
    metric.opaque_frame = not np.any(alpha < 250)
    if metric.opaque_frame:
        # Spatial variation per channel keeps solid saturated colours blank.
        if np.sqrt(pixels[:, :, :3].var(axis=(0, 1)).mean()) < 1:
            metric.failures.append("blank opaque frame")
        return
    metric.stray_speck_count, metric.stray_speck_pixels = measure_stray_specks(pixels)
    if metric.stray_speck_pixels > cfg.max_stray_speck_pixels:
        metric.failures.append(
            f"stray_specks: {metric.stray_speck_count} specks ({metric.stray_speck_pixels} px)")
    if metric.alpha_ratio < cfg.min_alpha_ratio:
        metric.failures.append("alpha_ratio below minimum")
    labels, stats, interior = _interior_components(~fg)
    if cavities is not None:
        holes = _motion_holes(labels, stats, interior, cavities)
    else:
        holes_mask = interior[labels]
        if content is not None:
            holes_mask &= content
        holes = int(holes_mask.sum())
    metric.interior_hole_pixels = holes
    metric.interior_hole_ratio = holes / max(1, int(fg.sum()) + holes)
    if metric.interior_hole_ratio > cfg.max_interior_hole_ratio:
        metric.failures.append("interior_hole_ratio above maximum")
    metric.border_clip_ratio = float(max(fg[0].mean(), fg[:-1, 0].sum() / frame.height,
                                         fg[:-1, -1].sum() / frame.height))
    if metric.border_clip_ratio > cfg.max_border_clip_ratio:
        metric.failures.append("border_clip_ratio above maximum")


def inspect_pose_renders(render_paths, *, config: QAConfig | None = None,
                         pose_names: list[str] | None = None,
                         reference_image_path: str | Path | None = None,
                         grid_columns: int = 3) -> list[PoseMetric]:
    paths = list(render_paths)
    names = pose_names or []
    cfg = config or QAConfig()
    neutral = names.index("neutral") if "neutral" in names else 0
    reference = None
    if reference_image_path:
        with Image.open(reference_image_path) as source:
            reference = source.convert("RGBA")
    contents = {}
    cavities = {}
    results = []
    for i, (path, frame, error) in enumerate(_frames(paths, len(names), grid_columns)):
        name = names[i] if i < len(names) else Path(path).stem
        metric = PoseMetric(pose_name=name, image_path=str(path), width=0, height=0,
                            alpha_ratio=0, interior_hole_pixels=0, interior_hole_ratio=0,
                            border_clip_ratio=0, passed=False)
        if error:
            metric.failures.append(error)
        else:
            content = None
            if reference is not None:
                if frame.size not in contents:
                    scaled = reference.resize(frame.size, Image.Resampling.LANCZOS)
                    contents[frame.size] = _reference_content(scaled)
                content = contents[frame.size]
            if content is not None and i != neutral:
                if frame.size not in cavities:
                    cavities[frame.size] = _reference_cavities(content)
                _measure(metric, frame, cfg, content, cavities[frame.size])
            else:
                _measure(metric, frame, cfg, content)
            if reference is not None and i == neutral:
                metric.neutral_mae = _neutral_error(frame, reference)
                if metric.neutral_mae > cfg.max_neutral_mae:
                    metric.failures.append("neutral_mae above maximum")
        metric.passed = not metric.failures
        results.append(metric)
    baseline = next((m for m in results if m.pose_name == "neutral"), None)
    if baseline is None and results and not names:
        baseline = results[0]
    if baseline and baseline.width:
        for metric in results:
            if metric is baseline or metric.opaque_frame:
                continue
            delta = max(0.0, metric.interior_hole_ratio - baseline.interior_hole_ratio)
            metric.motion_hole_delta = delta
            added = metric.interior_hole_pixels - baseline.interior_hole_pixels
            if (delta > cfg.max_motion_hole_increase_ratio and added >= 16
                    and "interior_hole_ratio above maximum" not in metric.failures):
                metric.failures.append(f"motion_hole_tear: +{delta:.4f} vs neutral")
                metric.passed = False
    return results


def build_qa_edge_sheet(neutral_image_path, output_path, *, regions=None, scale=4) -> Path | None:
    from ..postprocess.edge_cleaner import render_dual_backdrop_tile

    try:
        if isinstance(neutral_image_path, Image.Image):
            frame = neutral_image_path.convert("RGBA")
        else:
            with Image.open(neutral_image_path) as image:
                frame = image.convert("RGBA")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return None
    alpha = frame.getchannel("A")
    bounds = alpha.getbbox()
    if not bounds or alpha.getextrema()[0] == 255:
        return None
    w, h = frame.size
    side = min(w, h, max(80, min(180, max(w, h)//5)))
    rgba = np.asarray(frame)
    boxes = []

    def add(x, y):
        left = max(0, min(w-side, round(x)-side//2))
        top = max(0, min(h-side, round(y)-side//2))
        box = left, top, left+side, top+side
        if box not in boxes:
            boxes.append(box)

    # Snap to a real alpha transition, including silhouettes touching the canvas.
    mask = rgba[..., 3]
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    rows = np.flatnonzero(edge.any(axis=1))

    def outline(x, y):
        if not rows.size:
            return x, y
        row = int(rows[np.argmin(abs(rows-y))])
        xs = np.flatnonzero(edge[row])
        return int(xs[np.argmin(abs(xs-x))]), row

    face = (regions or {}).get("face")
    if face and len(face) == 4:
        x0, y0, x1, y1 = face
        cheek = y0 + min((y1-y0)/2, side/4)
        x, y = outline(x0, cheek)
        if max(abs(x-x0), abs(y-cheek)) <= side//2:
            add(x, y)
        else:
            add(x0, cheek)
    left, top, right, bottom = bounds
    add(*outline(right if boxes else left, (top+bottom)//2))
    tiles = [render_dual_backdrop_tile(rgba, box, scale=scale) for box in boxes]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack(tiles)).save(output)
    return output


def build_qa_contact_sheet(render_paths, output_path, *, pose_metrics=None, columns=3,
                           tile_size=256) -> Path:
    paths = list(render_paths)
    metrics = pose_metrics if pose_metrics is not None else inspect_pose_renders(paths)
    if columns < 1 or tile_size < 1:
        raise ValueError("invalid sheet dimensions")
    rows = max(1, (len(metrics) + columns - 1) // columns)
    stride = tile_size + 24
    sheet = Image.new("RGB", (tile_size * columns, stride * rows), "#202631")
    draw = ImageDraw.Draw(sheet)
    if not paths:
        draw.text((8, 6), "FAIL - no renders", fill="salmon")
    board = Image.new("RGB", (tile_size, tile_size), "#eeeeee")
    squares = ImageDraw.Draw(board)
    for y in range(0, tile_size, 16):
        for x in range(y % 32, tile_size, 32):
            squares.rectangle((x, y, x+15, y+15), fill="#cccccc")
    for i, (_, frame, _) in enumerate(_frames(paths, len(metrics), columns)):
        m = metrics[i]
        x, y = i % columns * tile_size, i // columns * stride
        sheet.paste(board, (x, y))
        if frame:
            frame.thumbnail(board.size, Image.Resampling.LANCZOS)
            sheet.paste(frame, (x+(tile_size-frame.width)//2, y+(tile_size-frame.height)//2), frame)
        color = "#23bb79" if m.passed else "#ef5350"
        draw.rectangle((x, y, x+tile_size-1, y+stride-1), outline=color, width=3)
        status = "PASS" if m.passed else "FAIL"
        draw.text((x+6, y+tile_size+4), f"{status}  {m.pose_name}", fill="white")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, format="PNG")
    return output


def write_qa_html_report(report: QAReport, output_path, *, reference_image_path=None,
                         heatmap_after_path=None, pre_rig_audit=None, layer_diagnostics=None) -> Path:
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Pose QA</title>',
             '<body class="qa-document">',
             f'<h1>{escape(report.summary)}</h1>',
             f'<p>Postprocess MAE: {escape(str(report.postprocess_mae_after))}</p>']
    if report.bypassed_gates:
        parts.append('<section>'
                     '<h2>Bypassed soft gates</h2>'
                     f'<p>Reason: {escape(report.bypass_reason or "")}</p><ul>')
        parts.extend(f"<li>{escape(f)}</li>" for f in report.bypassed_gates)
        parts.append("</ul></section>")
    policy = {True: "allowed", False: "fail QA", None: "unknown"}[report.allow_export_warnings]
    parts.append(f"<p>Export warnings: {policy}</p>")
    review = {True: "enabled", False: "disabled", None: "unknown"}[report.use_visual_review]
    minimum = report.min_visual_score if report.min_visual_score is not None else "unknown"
    score = report.final_score if report.final_score is not None else "N/A"
    parts.append(f"<p>Visual review: {review} | Minimum score: {minimum} | Final score: {score}</p>")
    audit = pre_rig_audit or {}
    if pre_rig_audit is not None or layer_diagnostics is not None:
        values = {**(layer_diagnostics or {}), **audit, **(audit.get("structure_checks") or {})}
        parts.append("<h2>Pre-Rig &amp; Pixel Diagnostics</h2><table>")
        for key in ("p99_max_channel_diff", "pct_pixels_le8", "imprint_pairs", "max_imprint_corr",
                    "semi_ring_leak_pixels", "fragmented_layers", "max_layer_components",
                    "total_far_stray_pixels", "jaw_jitter_pct", "back_hair_face_cov_pct",
                    "min_visible_texture_ratio"):
            value = values.get(key, "N/A")
            if key in ("imprint_pairs", "fragmented_layers") and isinstance(value, (list, dict)):
                value = len(value)
            parts.append(f'<tr><th scope="row">{key}</th><td>{escape(str(value))}</td></tr>')
        parts.append("</table>")
    for title, path, optional in (("Pose review", report.contact_sheet_path, False),
                                  ("Edge &amp; Halo Audit (400%)", report.edge_sheet_path, True),
                                  ("Reference", reference_image_path, True),
                                  ("Heatmap", heatmap_after_path, True),
                                  ("Pre-Rig Cyan Backdrop", audit.get("cyan_preview_path"), True),
                                  ("Pre-Rig Exposure &amp; Stray Map", audit.get("exposure_map_path"), True)):
        if path:
            image = Path(path)
            if not image.is_absolute() and not image.exists():
                image = output.parent / image
            image = image.resolve()
            if optional and not image.is_file():
                continue
            if image.parent == output.parent:
                src = quote(image.name)
            else:
                buffer = BytesIO()
                with Image.open(image) as source:
                    source.save(buffer, format="PNG")
                src = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
            parts.append(f'<h2>{title}</h2><img alt="{title}" src="{escape(src)}">')
    if any(m.region_change for record in report.rounds for m in record.pose_metrics):
        parts.append('<h2>Facial detail</h2><img src="qa_detail_sheet.png" alt="Face poses">')
    for record in report.rounds:
        status = "PASS" if record.passed else "FAIL"
        summary = " | ".join(f"{key}: {escape(str(record.diagnostics.get(key, 'N/A')))}"
                             for key in ("max_motion_hole_delta", "max_stray_speck_pixels",
                                         "bilateral_asymmetry_ratio"))
        parts.append(f"<h2>Round {escape(str(record.round_index))} / {status}</h2><p>{summary}</p>"
                     "<table><tr><th>Pose<th>Alpha<th>Holes<th>Clip<th>MAE<th>Specks (px)<th>Result</tr>")
        for m in record.pose_metrics:
            values = [m.pose_name, f"{m.alpha_ratio:.2%}", f"{m.interior_hole_ratio:.2%}",
                      f"{m.border_clip_ratio:.2%}", str(m.neutral_mae),
                      f"{m.stray_speck_count} ({m.stray_speck_pixels})", ", ".join(m.failures) or "PASS"]
            parts.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in values) + "</tr>")
        for m in record.pose_metrics:
            if m.region_mae or m.region_change:
                values = m.region_mae or m.region_change
                label = "source MAE" if m.region_mae else "motion vs neutral"
                text = ", ".join(f"{key} {value:.2f}" for key, value in values.items())
                parts.append(f"<tr><td>{escape(m.pose_name)}<td colspan=6>{label} / {escape(text)}</tr>")
        details = record.model_dump_json(indent=2, exclude={"pose_metrics"})
        parts.append(f"</table><pre>{escape(details)}</pre>")
    output.write_text("\n".join(parts + ["</body></html>", ""]), encoding="utf-8", newline="\n")
    return output
