from pathlib import Path

import numpy as np
from PIL import Image

from ..postprocess.edge_cleaner import clean_face_layer, refine_edges_with_matte
from ..postprocess.pixel_restorer import Layer, composite, protected, quality, restore_layers
from ..postprocess.psd_builder import build_layered_psd
from ..schema.project import LayerManifest, PostprocessReport


def read_manifest(path):
    return LayerManifest.model_validate_json(Path(path).read_bytes())


def load_images(path):
    manifest = read_manifest(path)
    root = Path(path).parent
    size = manifest.canvas_width, manifest.canvas_height
    with Image.open(root / manifest.reference_image) as image:
        if image.size != size:
            raise ValueError("reference_image size differs from canvas")
        reference = np.array(image.convert("RGBA"))
    layers = []
    for spec in sorted(manifest.layers, key=lambda s: s.z_index):
        canvas = Image.new("RGBA", size)
        with Image.open(root / spec.image_path) as image:
            canvas.paste(image.convert("RGBA"), (spec.left, spec.top))
        layers.append(Layer(spec, np.array(canvas)))
    return layers, reference


def clean_faces(layers):
    stats = {}
    eyes = []
    cover = np.zeros(layers[0].rgba.shape[:2], bool)
    for layer in reversed(layers):
        s = layer.spec
        if s.alternative or not s.visible or not s.opacity:
            continue
        if s.role == "eye":
            eyes.append(layer.rgba[..., 3])
            continue
        if s.role == "face":
            clean, counts = clean_face_layer(layer.rgba, eyes)
            guard = protected(cover)
            clean[guard] = layer.rgba[guard]
            counts["changed_pixels"] = int(np.any(clean != layer.rgba, axis=2).sum())
            stats[s.id] = counts
            layer.rgba = clean
        if s.blend_mode == "normal":
            cover |= layer.rgba[..., 3] > 0
    return stats


def run_refine_pipeline(manifest_path, output_dir, *, enable_edge_refine=True,
                        enable_face_clean=True, build_psd=True, max_shift=None) -> PostprocessReport:
    layers, reference = load_images(manifest_path)
    before, heat_before = quality(composite(layers, reference), reference)
    reports = restore_layers(layers, reference, max_shift=max_shift)
    edges = refine_edges_with_matte(layers, reference) if enable_edge_refine else {}
    faces = clean_faces(layers) if enable_face_clean else {}
    preview = composite(layers, reference)
    after, heat_after = quality(preview, reference)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    psd = out / "model.psd"
    if build_psd:
        build_layered_psd(layers, psd, preview)
    first, last = out / "heatmap_before.png", out / "heatmap_after.png"
    Image.fromarray(heat_before).save(first)
    Image.fromarray(heat_after).save(last)
    report = PostprocessReport(
        layers=reports, mae_before=before, mae_after=after,
        heatmap_before_path=str(first), heatmap_after_path=str(last),
        edge_removed_pixels=edges, face_clean_stats=faces,
        psd_path=str(psd) if build_psd else None,
    )
    (out / "postprocess_report.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    return report
