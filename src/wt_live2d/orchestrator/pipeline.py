from pathlib import Path

import numpy as np
from PIL import Image

from ..postprocess.edge_cleaner import (clean_face_layer, refine_edges_with_matte,
                                        refine_layer_edges_topology_safe, summarize_edges)
from ..postprocess.pixel_restorer import (Layer, composite, fill_seams, layer_error_diagnostics,
                                          protected, quality, restore_layers)
from ..postprocess.psd_builder import build_layered_psd, staging_directory
from ..qa.pre_rig_audit import audit_layers_pre_rig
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


def pad_canvas(layers, reference, preview, pad):
    """Add transparent head-room so rig motion is not clipped by the canvas edge."""
    x, y = pad
    if x < 0 or y < 0:
        raise ValueError("canvas margin must be non-negative")
    if not x and not y:
        return layers, reference, preview
    padded = [Layer(layer.spec, np.pad(layer.rgba, ((y, y), (x, x), (0, 0))))
              for layer in layers]
    return (padded,
            np.pad(reference, ((y, y), (x, x), (0, 0))),
            np.pad(preview, ((y, y), (x, x), (0, 0))))


def feature_regions(layers):
    regions = {}
    for group in ("face", "eye", "mouth"):
        boxes = [Image.fromarray(l.rgba[..., 3]).getbbox() for l in layers
                 if l.spec.role == group and not l.spec.alternative and l.spec.visible]
        boxes = [box for box in boxes if box]
        if boxes:
            regions[group] = [fn(box[i] for box in boxes) for i, fn in enumerate((min, min, max, max))]
    return regions


def margin_pixels(shape, margin):
    """Per-axis border for a canvas of shape (H, W, ...); keeps the aspect ratio."""
    if margin < 0:
        raise ValueError("canvas margin must be non-negative")
    height, width = shape[:2]
    return [round(width * margin), round(height * margin)] if margin else []


def run_refine_pipeline(manifest_path, output_dir, *, enable_edge_refine=True,
                        enable_face_clean=True, build_psd=True, max_shift=None,
                        canvas_margin=0.0, rebuild_source=False) -> PostprocessReport:
    layers, reference = load_images(manifest_path)
    before, heat_before = quality(composite(layers, reference), reference, white_background=rebuild_source)
    reconstruction = {}
    edge_quality = {}
    raw_layers = None
    if rebuild_source:
        from ..splitters.source_parts import rebuild_parts

        raw_layers = layers
        layers, reconstruction = rebuild_parts(layers, reference)
        edge_quality = reconstruction["edge_defringe"]
        reports, edges, faces, seams = [], {}, {}, {}
    else:
        reports = restore_layers(layers, reference, max_shift=max_shift)
        edges = refine_edges_with_matte(layers, reference) if enable_edge_refine else {}
        faces = clean_faces(layers) if enable_face_clean else {}
        seams = fill_seams(layers, reference)
        if enable_edge_refine:
            stats = {}
            for layer in layers:
                spec = layer.spec
                if (spec.visible and not spec.alternative and spec.blend_mode == "normal"
                        and spec.role not in ("shadow", "highlight")):
                    layer.rgba, stats[spec.id] = refine_layer_edges_topology_safe(layer.rgba)
            edge_quality = summarize_edges(stats)
    preview = composite(layers, reference)
    after, heat_after = quality(preview, reference, white_background=rebuild_source)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    margin = margin_pixels(reference.shape[:2], canvas_margin)
    psd = out / "model.psd"
    prefix = "preview_" if not build_psd and psd.exists() else ""
    diagnostics = layer_error_diagnostics(layers, preview, reference, white_background=rebuild_source)
    # Preserve the original file set for plain refine and existing PSD previews.
    audit_dir = out if not prefix and (rebuild_source or any(margin)) else None
    audit = audit_layers_pre_rig(layers, reference, out_dir=audit_dir, raw_layers=raw_layers)
    del raw_layers
    if build_psd:
        if reconstruction:
            # The neutral composite excludes the opening. PSD2Live needs the
            # interior enabled in the source to animate it with ParamMouthOpenY.
            for layer in layers:
                if layer.spec.id.endswith("_mouth_cavity") and not layer.spec.alternative:
                    layer.spec = layer.spec.model_copy(update={"visible": True})
        padded = out / "model_reference.png"
        if any(margin):
            layers, reference, preview = pad_canvas(layers, reference, preview, margin)
            # Keep the previous reference intact if PSD export fails.
            with staging_directory(out) as stage:
                candidate = stage / padded.name
                Image.fromarray(reference).save(candidate)
                build_layered_psd(layers, psd, preview)
                candidate.replace(padded)
        else:
            build_layered_psd(layers, psd, preview)
            padded.unlink(missing_ok=True)
        if reconstruction:
            import hashlib
            with psd.open("rb") as stream:
                reconstruction["psd_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            names = {l.spec.name: l.spec.id for l in layers if l.spec.visible and not l.spec.alternative}
            reconstruction["parts"] = names
            reconstruction["regions"] = feature_regions(layers)
    first, last = out / f"{prefix}heatmap_before.png", out / f"{prefix}heatmap_after.png"
    Image.fromarray(heat_before).save(first)
    Image.fromarray(heat_after).save(last)
    report = PostprocessReport(
        layer_diagnostics=diagnostics, pre_rig_audit=audit,
        layers=reports, mae_before=before, mae_after=after,
        heatmap_before_path=str(first), heatmap_after_path=str(last),
        edge_removed_pixels=edges, face_clean_stats=faces, seam_fill_pixels=seams,
        canvas_margin_pixels=margin, reconstruction=reconstruction, edge_quality=edge_quality,
        psd_path=str(psd) if build_psd else None,
    )
    # A preview must not detach an existing PSD from its binding manifest.
    name = "preview_report.json" if not build_psd and psd.exists() else "postprocess_report.json"
    (out / name).write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    return report


def run_split_stage(client, image_path, plan, work_dir, *, backend="nb3", nine_view=False,
                    native_alpha=True, layer_ids=None, force=False, image_model="gemini-nano-banana-3",
                    strict_fail=False, grid_preset="core_face",
                    seethrough_python=None, seethrough_repo=None, seethrough_head_pass: bool = False):
    from ..splitters.base import write_json
    from ..splitters.nb3_splitter import generate_nine_view_sheet, run_nb3_split
    from ..splitters.seethrough_adapter import run_seethrough_split

    if backend == "seethrough":
        if layer_ids is not None or not native_alpha:
            raise ValueError("--layers and --chroma-fallback require nb3")
        options = dict(python_exe=seethrough_python, repo_dir=seethrough_repo)
        if seethrough_head_pass:
            options["head_pass"] = True
        report = run_seethrough_split(image_path, plan, work_dir, **options)
    elif backend == "nb3-grid":
        from ..splitters.grid_pack import run_nb3_grid_split

        report = run_nb3_grid_split(client, image_path, plan, work_dir, preset=grid_preset,
                                    layer_ids=layer_ids, force=force, image_model=image_model,
                                    strict_fail=strict_fail)
    elif backend == "nb3":
        report = run_nb3_split(client, image_path, plan, work_dir, native_alpha=native_alpha,
                               layer_ids=layer_ids, force=force, image_model=image_model,
                               strict_fail=strict_fail)
    else:
        raise ValueError("unknown splitter backend")
    if nine_view:
        report.nine_view = generate_nine_view_sheet(
            client, image_path, plan.recommended_crops, Path(work_dir) / "nine_view",
            chroma_key_hex=plan.chroma_key_hex, force=force, image_model=image_model)
    write_json(Path(work_dir) / "split_report.json", report.model_dump())
    return report


def run_qa_stage(out_dir, *, endpoint=None, **kwargs):
    from ..qa.qa_loop import run_qa_loop
    from ..rigging.psd2live_mcp import PSD2LiveMCPClient

    if endpoint and kwargs.get("mcp_client") is None:
        with PSD2LiveMCPClient(endpoint) as client:
            return run_qa_loop(out_dir, mcp_client=client, **kwargs)
    return run_qa_loop(out_dir, **kwargs)


def run_rig_stage(psd_path, output_dir, *, config=None, client=None,
                  nine_view_sheet_path=None, extra_edits=None, qa=False,
                  qa_config=None, qa_client=None, reference_image_path=None,
                  postprocess_report_path=None, package_vts: bool = False, vts_mode: str = "face",
                  vts_pack_zip: bool = False, vts_name: str | None = None):
    from ..rigging.auto_rigger import rig_connection, run_auto_rig
    from ..rigging.psd2live_mcp import PSD2LiveRigError
    from ..schema.rig import RigConfig

    cfg = config or RigConfig()
    options = dict(config=cfg, nine_view_sheet_path=nine_view_sheet_path, extra_edits=extra_edits)

    def finish(rig):
        if not package_vts or any(item.errors for item in rig.exports):
            return rig
        export = next((item for item in rig.exports if item.target == "moc3"), None)
        if export is None:
            return rig
        from ..rigging.vts_packager import package_vts_bundle_atomic_replace, resolve_face_box

        root = Path(output_dir)
        default = root / "exports" / "moc3"
        moc_dir = Path(export.output_path).parent if export.output_path else default
        if not any(moc_dir.glob("*.model3.json")):
            moc_dir = default
        ref = next((Path(path) for path in (reference_image_path, Path(psd_path).parent / "model_reference.png",
                                           root / "model_reference.png") if path and Path(path).is_file()), None)
        package_vts_bundle_atomic_replace(
            moc_dir, root / "exports" / "vts", model_name=vts_name or root.resolve().name,
            mode=vts_mode, reference_image=ref, face_box=resolve_face_box(ref, rig.regions.get("face")),
            bleed_textures=True, pack_zip=vts_pack_zip)
        return rig

    if not qa:
        return finish(run_auto_rig(psd_path, output_dir, client=client, **options))
    if not cfg.render_poses:
        raise ValueError("--qa requires pose rendering, remove --no-render")
    folder = Path(psd_path).resolve().parent
    if reference_image_path is None and (folder / "model_reference.png").is_file():
        reference_image_path = folder / "model_reference.png"
    if postprocess_report_path is None and (folder / "postprocess_report.json").is_file():
        postprocess_report_path = folder / "postprocess_report.json"
    with rig_connection(cfg, client) as mcp:
        rig = run_auto_rig(psd_path, output_dir, client=mcp, **options)
        result = run_qa_stage(
            output_dir, config=qa_config, mcp_client=mcp, gemini_client=qa_client,
            rig_report=rig, reference_image_path=reference_image_path,
            nine_view_sheet_path=nine_view_sheet_path, postprocess_report_path=postprocess_report_path,
            save_project_path=rig.project_file_path, reexport_targets=cfg.export_targets)
        rig.final_state = mcp.state
        (Path(output_dir) / "rig_report.json").write_text(
            rig.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
        if not result.passed:
            raise PSD2LiveRigError(f"{result.summary}, see {result.html_report_path}", rig)
    return finish(rig)


def run_end_to_end_pipeline(image_path, output_dir, *, client=None, planner_client=None, mode="preset", intent="",
                            apose=False, nine_view=False, native_alpha=True,
                            planner_model="gemini-4-neon", image_model="gemini-nano-banana-3",
                            enable_edge_refine=True, enable_face_clean=True,
                            build_psd=True, max_shift=None, canvas_margin=0.0, rebuild_source=False, rig=False,
                            rig_config=None, rig_client=None, qa=False, qa_config=None,
                            qa_client=None, package_vts: bool = False, vts_mode: str = "face",
                            vts_pack_zip: bool = False, vts_name: str | None = None) -> PostprocessReport:
    from ..splitters.gemini_client import build_gemini_client_from_env, _close
    from ..splitters.nb3_splitter import convert_to_apose, plan_with_gemini

    if qa and not rig:
        raise ValueError("--qa requires --rig")
    if qa and rig_config and not rig_config.render_poses:
        raise ValueError("--qa requires pose rendering")
    if rig and not build_psd:
        raise ValueError("--rig requires PSD output, remove --no-psd")
    if max_shift is not None and max_shift < 0:
        raise ValueError("max_shift must be non-negative")
    owned = client is None
    if owned:
        client = build_gemini_client_from_env()
    planner = planner_client or client
    try:
        root = Path(output_dir)
        if apose:
            image_path = convert_to_apose(client, image_path, root / "apose.png", image_model=image_model)
        plan = plan_with_gemini(planner, image_path, mode=mode, intent=intent, planner_model=planner_model)
        split = run_split_stage(client, image_path, plan, root, nine_view=nine_view,
                                native_alpha=native_alpha, image_model=image_model, strict_fail=True)
        report = run_refine_pipeline(split.manifest_path, root, enable_edge_refine=enable_edge_refine,
                                     enable_face_clean=enable_face_clean, build_psd=build_psd,
                                     max_shift=max_shift, canvas_margin=canvas_margin, rebuild_source=rebuild_source)
        if rig:
            from ..rigging.psd2live_mcp import PSD2LiveRigError

            # The padded QA reference matches the padded PSD canvas.
            qa_reference = root / "model_reference.png" if any(report.canvas_margin_pixels) else image_path
            result = run_rig_stage(report.psd_path, root, config=rig_config, client=rig_client,
                                   package_vts=package_vts, vts_mode=vts_mode,
                                   vts_pack_zip=vts_pack_zip, vts_name=vts_name,
                                   qa=qa, qa_config=qa_config, qa_client=planner if qa_client is None else qa_client,
                                   reference_image_path=qa_reference, postprocess_report_path=root / "postprocess_report.json",
                                   nine_view_sheet_path=split.nine_view.sheet_path if split.nine_view else None)
            if any(export.errors for export in result.exports):
                raise PSD2LiveRigError(f"Export errors, see {root / 'rig_report.json'}", result)
        return report
    finally:
        if owned:
            _close(client)
