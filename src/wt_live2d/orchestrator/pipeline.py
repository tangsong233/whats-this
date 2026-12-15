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


def run_split_stage(client, image_path, plan, work_dir, *, backend="nb3", nine_view=False,
                    native_alpha=True, layer_ids=None, force=False, image_model="gemini-nano-banana-3",
                    strict_fail=False, grid_preset="core_face",
                    seethrough_python=None, seethrough_repo=None):
    from ..splitters.base import write_json
    from ..splitters.nb3_splitter import generate_nine_view_sheet, run_nb3_split
    from ..splitters.seethrough_adapter import run_seethrough_split

    if backend == "seethrough":
        if layer_ids is not None or not native_alpha:
            raise ValueError("--layers and --chroma-fallback require nb3")
        report = run_seethrough_split(image_path, plan, work_dir, python_exe=seethrough_python,
                                      repo_dir=seethrough_repo)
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
                  postprocess_report_path=None):
    from ..rigging.auto_rigger import rig_connection, run_auto_rig
    from ..rigging.psd2live_mcp import PSD2LiveRigError
    from ..schema.rig import RigConfig

    cfg = config or RigConfig()
    options = dict(config=cfg, nine_view_sheet_path=nine_view_sheet_path, extra_edits=extra_edits)
    if not qa:
        return run_auto_rig(psd_path, output_dir, client=client, **options)
    if not cfg.render_poses:
        raise ValueError("--qa requires pose rendering, remove --no-render")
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
        return rig


def run_end_to_end_pipeline(image_path, output_dir, *, client=None, planner_client=None, mode="preset", intent="",
                            apose=False, nine_view=False, native_alpha=True,
                            planner_model="gemini-4-neon", image_model="gemini-nano-banana-3",
                            enable_edge_refine=True, enable_face_clean=True,
                            build_psd=True, max_shift=None, rig=False,
                            rig_config=None, rig_client=None, qa=False, qa_config=None,
                            qa_client=None) -> PostprocessReport:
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
                                     max_shift=max_shift)
        if rig:
            from ..rigging.psd2live_mcp import PSD2LiveRigError

            result = run_rig_stage(report.psd_path, root, config=rig_config, client=rig_client,
                                   qa=qa, qa_config=qa_config, qa_client=planner if qa_client is None else qa_client,
                                   reference_image_path=image_path, postprocess_report_path=root / "postprocess_report.json",
                                   nine_view_sheet_path=split.nine_view.sheet_path if split.nine_view else None)
            if any(export.errors for export in result.exports):
                raise PSD2LiveRigError(f"Export errors, see {root / 'rig_report.json'}", result)
        return report
    finally:
        if owned:
            _close(client)
