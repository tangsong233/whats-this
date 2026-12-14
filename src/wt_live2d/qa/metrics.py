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


def _measure(metric, frame, cfg):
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
    if metric.alpha_ratio < cfg.min_alpha_ratio:
        metric.failures.append("alpha_ratio below minimum")
    count, labels = cv2.connectedComponents((~fg).astype(np.uint8))
    interior = np.ones(count, dtype=bool)
    interior[0] = False
    interior[labels[[0, -1], :]] = False
    interior[labels[:, [0, -1]]] = False
    holes = int(interior[labels].sum())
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
    results = []
    for i, (path, frame, error) in enumerate(_frames(paths, len(names), grid_columns)):
        name = names[i] if i < len(names) else Path(path).stem
        metric = PoseMetric(pose_name=name, image_path=str(path), width=0, height=0,
                            alpha_ratio=0, interior_hole_pixels=0, interior_hole_ratio=0,
                            border_clip_ratio=0, passed=False)
        if error:
            metric.failures.append(error)
        else:
            _measure(metric, frame, cfg)
            if reference_image_path and i == neutral:
                with Image.open(reference_image_path) as ref:
                    metric.neutral_mae = _neutral_error(frame, ref.convert("RGBA"))
                if metric.neutral_mae > cfg.max_neutral_mae:
                    metric.failures.append("neutral_mae above maximum")
        metric.passed = not metric.failures
        results.append(metric)
    return results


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
                         heatmap_after_path=None) -> Path:
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Pose QA</title>',
             '<style>body{font:16px system-ui;background:#161b24;color:#eef;margin:4% auto;'
             'max-width:960px}img{max-width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}'
             'td,th{padding:.5em;text-align:left;border-bottom:1px solid #445}</style>',
             f'<h1>{escape(report.summary)}</h1>',
             f'<p>Postprocess MAE: {escape(str(report.postprocess_mae_after))}</p>']
    for title, path, optional in (("Pose review", report.contact_sheet_path, False),
                                  ("Reference", reference_image_path, True),
                                  ("Heatmap", heatmap_after_path, True)):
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
    for record in report.rounds:
        status = "PASS" if record.passed else "FAIL"
        parts.append(f"<h2>Round {escape(str(record.round_index))} / {status}</h2>"
                     "<table><tr><th>Pose<th>Alpha<th>Holes<th>Clip<th>MAE<th>Result</tr>")
        for m in record.pose_metrics:
            values = [m.pose_name, f"{m.alpha_ratio:.2%}", f"{m.interior_hole_ratio:.2%}",
                      f"{m.border_clip_ratio:.2%}", str(m.neutral_mae), ", ".join(m.failures) or "PASS"]
            parts.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in values) + "</tr>")
        details = record.model_dump_json(indent=2, exclude={"pose_metrics"})
        parts.append(f"</table><pre>{escape(details)}</pre>")
    output.write_text("\n".join(parts + ["</html>", ""]), encoding="utf-8", newline="\n")
    return output
