import argparse
import json
import os
import re
from pathlib import Path
import sys

import cv2
from pydantic import ValidationError

from .orchestrator.pipeline import (
    read_manifest, run_end_to_end_pipeline, run_refine_pipeline, run_qa_stage, run_rig_stage, run_split_stage,
)
from .rigging import psd2live_mcp
from .schema.rig import RigConfig
from .schema.qa import QAConfig


def _csv(value):
    return [item.strip() for item in value.split(",")]


def _rig_config(args, **options):
    return RigConfig(back_hair_mode=args.back_hair_mode, render_face_closeup=not args.no_face_closeup,
                     mouth_outline=not args.no_mouth_outline, head_strength=args.head_strength,
                     body_strength=args.body_strength, **options)


def _qa_config(args, visual_review, **options):
    from .splitters.gemini_client import planner_model_from_env

    return QAConfig(use_visual_review=visual_review,
                    reviewer_model=planner_model_from_env(QAConfig().reviewer_model),
                    max_motion_hole_increase_ratio=args.max_motion_hole_delta,
                    max_stray_speck_pixels=args.max_stray_specks,
                    max_bilateral_asymmetry_ratio=args.max_bilateral_asymmetry,
                    bypass_gates=[gate for value in args.bypass_gate for gate in _csv(value) if gate],
                    bypass_reason=args.bypass_reason,
                    review_include_audit_sheets=args.review_include_audit_sheets,
                    **options)


def _generation(args):
    from .schema.split import SplitPlan
    from .splitters.base import write_json
    from .splitters.gemini_client import (
        _close, build_image_client_from_env, build_planner_client_from_env,
        image_backend, image_model_from_env, planner_model_from_env,
    )
    from .splitters.nb3_splitter import IMAGE_MODEL, PLANNER_MODEL, plan_with_gemini

    planner = planner_model_from_env(PLANNER_MODEL)
    root = Path(args.out)
    if args.command == "unpack-seethrough-psd":
        from .splitters.seethrough_adapter import unpack_seethrough_psd

        plan = SplitPlan.model_validate_json(Path(args.plan).read_bytes()) if args.plan else None
        report = unpack_seethrough_psd(args.psd, args.image, root, plan)
        print(report.model_dump_json(indent=2))
    elif args.command in ("export-grid-pack", "import-grid", "export-prompt-pack", "import-layer", "import-nine-view"):
        from .splitters.prompt_pack import export_prompt_pack, import_layer_image, import_nine_view_image

        plan = SplitPlan.model_validate_json(Path(args.plan).read_bytes())
        if args.command == "export-grid-pack":
            from .splitters.grid_pack import export_grid_pack

            result = export_grid_pack(args.image, plan, root, preset=args.preset,
                                      layer_ids=_csv(args.layers) if args.layers is not None else None)
        elif args.command == "import-grid":
            from .splitters.grid_pack import import_grid_sheet_image

            path = Path(args.file)
            result = import_grid_sheet_image(path.read_bytes(), args.image, plan, root, filename=path.name,
                                             sheet_id=args.sheet_id, preset=args.preset, matte_mode=args.matte)
        elif args.command == "export-prompt-pack":
            result = export_prompt_pack(args.image, plan, root,
                                        layer_ids=_csv(args.layers) if args.layers is not None else None)
        elif args.command == "import-nine-view":
            path = Path(args.file)
            result = import_nine_view_image(path.read_bytes(), args.image, plan, root,
                                            view_key=args.view, filename=path.name)
        else:
            path = Path(args.file)
            result = import_layer_image(path.read_bytes(), args.image, plan, root, filename=path.name,
                                        part_id=args.part_id, matte_mode=args.matte, placement=args.placement)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "plan":
        client = build_planner_client_from_env() if args.mode == "dynamic" else None
        try:
            plan = plan_with_gemini(client, args.image, mode=args.mode, intent=args.intent,
                                    planner_model=planner)
        finally:
            _close(client)
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / "plan.json", plan.model_dump())
        print(root / "plan.json")
    elif args.command == "split":
        plan = SplitPlan.model_validate_json(Path(args.plan).read_bytes())
        needs_image = args.backend in ("nb3", "nb3-grid") or args.nine_view
        model = image_model_from_env(IMAGE_MODEL) if needs_image else IMAGE_MODEL
        client = build_image_client_from_env() if needs_image else None
        ids = [key.strip() for key in args.layers.split(",")] if args.layers is not None else None
        try:
            report = run_split_stage(
                client, args.image, plan, root, backend=args.backend, nine_view=args.nine_view, grid_preset=args.grid_preset,
                seethrough_head_pass=args.seethrough_head_pass,
                native_alpha=not args.chroma_fallback, layer_ids=ids, force=args.force, image_model=model)
        finally:
            _close(client)
        print(report.model_dump_json(indent=2))
        return int(bool(report.failed_layers))
    else:
        if args.qa and not args.rig:
            raise ValueError("--qa requires --rig")
        if (args.rig and not args.no_psd and not os.getenv("PSD2LIVE_MCP_TOKEN", "").strip()
                and not psd2live_mcp.discover_local_psd2live_mcp()[1]):
            raise ValueError("PSD2LIVE_MCP_TOKEN is required")
        model = image_model_from_env(IMAGE_MODEL)
        # Dynamic planning and QA use the pipeline's combined client factory.
        image_only = args.mode == "preset" and not args.qa and image_backend() != "gemini"
        client = build_image_client_from_env() if image_only else None
        try:
            report = run_end_to_end_pipeline(
                args.image, root, client=client, mode=args.mode, intent=args.intent, apose=args.apose,
                nine_view=args.nine_view, native_alpha=not args.chroma_fallback,
                planner_model=planner, image_model=model, build_psd=not args.no_psd,
                enable_edge_refine=not args.no_edge_refine, enable_face_clean=not args.no_face_clean,
                max_shift=args.max_shift, canvas_margin=args.canvas_margin, rebuild_source=args.rebuild_source, rig=args.rig, qa=args.qa,
                qa_config=_qa_config(args, args.qa_visual_review),
                package_vts=args.package_vts, vts_mode=args.vts_mode,
                vts_pack_zip=args.vts_pack_zip, vts_name=args.vts_name,
                rig_config=_rig_config(args, export_targets=_csv(args.rig_targets)) if args.rig else None)
        finally:
            _close(client)
        print(f"MAE {report.mae_before:.4f} -> {report.mae_after:.4f}")
    return 0


def _audit_motion(args):
    from .qa.motion_audit import audit_mesh_trace, audit_motion_contacts

    def load(path):
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))

    if (args.contact_trace is None) != (args.contact_profile is None):
        raise ValueError("--contact-trace and --contact-profile must be used together")
    if args.mesh_trace is not None:
        result = audit_mesh_trace(load(args.mesh_trace), min_rest_double_area=args.min_rest_area,
                                  collapse_ratio=args.collapse_ratio)
    else:
        result = audit_motion_contacts(load(args.contact_trace), load(args.contact_profile))
    report = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report + "\n", encoding="utf-8", newline="\n")
    print(report)
    return 0 if result["passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="wt-live2d", description="Live2D split and refinement")
    commands = parser.add_subparsers(required=True, dest="command")
    package = commands.add_parser("package-vts", help="Build a VTube Studio runtime bundle")
    package.add_argument("--moc-dir", type=Path, required=True)
    package.add_argument("--out", type=Path, required=True)
    package.add_argument("--name")
    package.add_argument("--mode", choices=("face", "mouse"), default="face")
    package.add_argument("--reference", type=Path)
    package.add_argument("--face-box")
    package.add_argument("--rig-report", type=Path)
    package.add_argument("--no-bleed", action="store_true")
    package.add_argument("--pack-zip", action="store_true")
    motion = commands.add_parser("audit-motion", help="audit a sampled mesh or contact trace")
    trace = motion.add_mutually_exclusive_group(required=True)
    trace.add_argument("--mesh-trace")
    trace.add_argument("--contact-trace")
    motion.add_argument("--contact-profile")
    motion.add_argument("--min-rest-area", type=float, default=1.0)
    motion.add_argument("--collapse-ratio", type=float, default=.05)
    motion.add_argument("--out")
    panel = commands.add_parser("panel", help="serve the local Live2D studio")
    panel.add_argument("--host", default="127.0.0.1")
    panel.add_argument("--port", type=int, default=8780)
    panel.add_argument("--projects-dir", default="work/panel_projects")
    panel.add_argument("--open", action="store_true", help="open the studio in your browser")
    validate = commands.add_parser("validate-manifest", help="validate manifest schema and layer IDs")
    refine = commands.add_parser("refine", help="align, restore, clean and export layers")
    for command in (validate, refine):
        command.add_argument("--manifest", required=True)
    plan = commands.add_parser("plan", help="prepare an offline preset or dynamic split plan")
    split = commands.add_parser("split", help="generate layers and a manifest")
    run = commands.add_parser("run", help="plan, split, refine and export")
    pack = commands.add_parser("export-prompt-pack", help="export references and browser prompts")
    layer = commands.add_parser("import-layer", help="matte and place a generated layer")
    nine = commands.add_parser("import-nine-view", help="import a head direction or a 3x3 sheet")
    nine.add_argument("--view", default="auto", choices=("auto", "sheet", "c", "l", "r", "u", "d", "ul", "ur", "dl", "dr"))
    nine.add_argument("--file", required=True)
    presets = ("core_face", "essential", "full")
    grid = commands.add_parser("export-grid-pack", help="export sprite sheet prompts and references")
    ingest = commands.add_parser("import-grid", help="slice and matte a sprite sheet")
    unpack = commands.add_parser("unpack-seethrough-psd", help="import a layered See-through PSD")
    unpack.add_argument("--psd", required=True)
    unpack.add_argument("--plan")
    for command in (grid, ingest):
        command.add_argument("--preset", choices=presets, default="core_face")
    grid.add_argument("--layers")
    ingest.add_argument("--sheet-id")
    ingest.add_argument("--file", required=True)
    ingest.add_argument("--matte", choices=("auto", "alpha", "chroma", "raw"), default="auto")
    pack.add_argument("--layers")
    layer.add_argument("--file", required=True)
    layer.add_argument("--part-id")
    layer.add_argument("--matte", choices=("auto", "alpha", "chroma", "raw"), default="auto")
    layer.add_argument("--placement", choices=("auto", "crop", "canvas"), default="auto")
    for command in (pack, layer, nine, grid, ingest):
        command.add_argument("--plan", required=True)
    for command in (refine, plan, split, run, pack, layer, nine, grid, ingest, unpack):
        command.add_argument("--out", required=True)
    for command in (plan, split, run, pack, layer, nine, grid, ingest, unpack):
        command.add_argument("--image", required=True)
    for command in (plan, run):
        command.add_argument("--mode", choices=("preset", "dynamic"), default="preset")
        command.add_argument("--intent", default="")
    for command in (split, run):
        command.add_argument("--chroma-fallback", action="store_true")
        command.add_argument("--nine-view", action="store_true")
    for command in (refine, run):
        command.add_argument("--no-edge-refine", action="store_true")
        command.add_argument("--no-face-clean", action="store_true")
        command.add_argument("--no-psd", action="store_true")
        command.add_argument("--max-shift", type=int)
        command.add_argument("--rebuild-source", action="store_true",
                             help="reconstruct visible preset parts from a closed-mouth reference")
        command.add_argument("--canvas-margin", type=float, default=0.0,
                             help="transparent head-room on every side, as a fraction of the long edge")
    split.add_argument("--plan", required=True)
    split.add_argument("--backend", choices=("nb3", "nb3-grid", "seethrough"), default="nb3")
    split.add_argument("--grid-preset", choices=presets, default="core_face")
    split.add_argument("--layers")
    split.add_argument("--seethrough-head-pass", action="store_true")
    split.add_argument("--force", action="store_true")
    run.add_argument("--apose", action="store_true")
    run.add_argument("--rig", action="store_true", help="run PSD2Live after PSD export")
    run.add_argument("--rig-targets", default="cmo3,moc3")
    rig = commands.add_parser("rig", help="model and export a PSD with PSD2Live")
    rig.add_argument("--psd", required=True)
    rig.add_argument("--out", required=True)
    rig.add_argument("--endpoint")
    rig.add_argument("--reference")
    rig.add_argument("--postprocess-report")
    rig.add_argument("--nine-view-sheet")
    rig.add_argument("--modifiers", default="recommended",
                     choices=("recommended", "empty", "minimal", "default", "full"))
    rig.add_argument("--presets", default="")
    rig.add_argument("--targets", default="cmo3,moc3")
    rig.add_argument("--no-render", action="store_true")
    rig.add_argument("--no-save-project", action="store_true")
    for command in (rig, run):
        command.add_argument("--package-vts", action="store_true")
        command.add_argument("--vts-mode", choices=("face", "mouse"), default="face")
        command.add_argument("--vts-pack-zip", action="store_true")
        command.add_argument("--vts-name")
        command.add_argument("--back-hair-mode", choices=("SIMULATION", "CLASSIC"), default="SIMULATION")
        command.add_argument("--no-face-closeup", action="store_true")
        command.add_argument("--no-mouth-outline", action="store_true")
        command.add_argument("--head-strength", type=float, default=0.52)
        command.add_argument("--body-strength", type=float, default=0.53)
        command.add_argument("--qa", action="store_true", help="check pose quality after rigging")
        command.add_argument("--qa-visual-review", action="store_true", help="enable QA with Gemini")
    qa = commands.add_parser("qa", help="check rendered poses and export diagnostics")
    qa.add_argument("--out", required=True)
    qa.add_argument("--renders", help="comma-separated PNG paths")
    qa.add_argument("--rig-report")
    qa.add_argument("--postprocess-report")
    qa.add_argument("--reference")
    qa.add_argument("--nine-view-sheet")
    qa.add_argument("--visual-review", action="store_true")
    qa.add_argument("--endpoint", help="active PSD2Live MCP endpoint for repairs")
    defaults = QAConfig()
    for command in (qa, rig, run):
        command.add_argument("--max-motion-hole-delta", type=float, default=defaults.max_motion_hole_increase_ratio)
        command.add_argument("--max-stray-specks", type=int, default=defaults.max_stray_speck_pixels)
        command.add_argument("--max-bilateral-asymmetry", type=float, default=defaults.max_bilateral_asymmetry_ratio)
        command.add_argument("--bypass-gate", action="append", default=[], help="repeat or comma-separate gate names")
        command.add_argument("--bypass-reason", help="required with --bypass-gate")
        command.add_argument("--review-include-audit-sheets", action="store_true")
    qa.add_argument("--max-repair-rounds", type=int, default=defaults.max_repair_rounds)
    qa.add_argument("--max-neutral-mae", type=float, default=defaults.max_neutral_mae)
    qa.add_argument("--max-hole-ratio", type=float, default=defaults.max_interior_hole_ratio)
    qa.add_argument("--max-border-clip", type=float, default=defaults.max_border_clip_ratio)
    qa.add_argument("--min-visual-score", type=float, default=defaults.min_visual_score)
    qa.add_argument("--fail-on-export-warnings", action="store_true")
    argv = sys.argv[1:] if argv is None else argv
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        if exc.code == 2 and argv[:1] in (["audit-motion"], ["package-vts"]):
            return 1
        raise
    if args.command in ("run", "rig"):
        args.qa = args.qa or args.qa_visual_review
    reviewer = None
    try:
        if args.command == "package-vts":
            from .rigging.vts_packager import package_vts_bundle, resolve_face_box

            box = None
            if args.face_box is not None:
                fields = args.face_box.split(",")
                if len(fields) != 4 or not all(re.fullmatch(r"[+-]?[0-9]+", n.strip()) for n in fields):
                    raise ValueError("Invalid face_box")
                box = tuple(map(int, fields))
            elif args.reference and args.rig_report:
                data = json.loads(args.rig_report.read_bytes())
                regions = data.get("regions") if isinstance(data, dict) else None
                if isinstance(regions, dict):
                    box = resolve_face_box(args.reference, regions.get("face"))
            report = package_vts_bundle(
                args.moc_dir, args.out, model_name=args.name, mode=args.mode,
                reference_image=args.reference, face_box=box, bleed_textures=not args.no_bleed, pack_zip=args.pack_zip,
            )
            print(json.dumps({k: report[k] for k in ("model_dir", "mode", "zip_path", "warnings")}))
            return 0
        if args.command == "audit-motion":
            return _audit_motion(args)
        if ((args.command == "qa" and args.visual_review)
                or (args.command == "rig" and args.qa_visual_review)):
            from .splitters.gemini_client import build_planner_client_from_env, planner_backend

            if planner_backend() == "openai_compat":
                reviewer = build_planner_client_from_env()
        if args.command == "panel":
            from .panel.server import create_panel_server

            with create_panel_server(args.host, args.port, projects_root=args.projects_dir) as server:
                url = f"http://{args.host}:{server.server_port}/"
                print(url, flush=True)
                if args.open:
                    import webbrowser
                    webbrowser.open(url)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    return 0
            return 0
        if args.command == "qa":
            config = _qa_config(
                args, args.visual_review, max_repair_rounds=args.max_repair_rounds,
                max_neutral_mae=args.max_neutral_mae, max_interior_hole_ratio=args.max_hole_ratio,
                max_border_clip_ratio=args.max_border_clip, min_visual_score=args.min_visual_score,
                allow_export_warnings=not args.fail_on_export_warnings)
            report = run_qa_stage(
                args.out, config=config, gemini_client=reviewer, endpoint=args.endpoint,
                render_paths=_csv(args.renders) if args.renders else None,
                rig_report_path=args.rig_report, postprocess_report_path=args.postprocess_report,
                reference_image_path=args.reference, nine_view_sheet_path=args.nine_view_sheet)
            print(report.model_dump_json(indent=2))
            return int(not report.passed)
        if args.command == "rig":
            config = _rig_config(
                args,
                endpoint=args.endpoint, modifiers=args.modifiers,
                simulation_presets=_csv(args.presets) if args.presets else [],
                export_targets=_csv(args.targets), render_poses=not args.no_render,
                save_project=not args.no_save_project,
            )
            report = run_rig_stage(args.psd, args.out, config=config, qa_client=reviewer,
                                   package_vts=args.package_vts, vts_mode=args.vts_mode,
                                   vts_pack_zip=args.vts_pack_zip, vts_name=args.vts_name,
                                   reference_image_path=args.reference,
                                   postprocess_report_path=args.postprocess_report,
                                   qa=args.qa, qa_config=_qa_config(args, args.qa_visual_review),
                                   nine_view_sheet_path=args.nine_view_sheet)
            print(report.model_dump_json(indent=2))
            return int(any(export.errors for export in report.exports))
        if args.command in ("plan", "split", "run", "export-prompt-pack", "import-layer", "import-nine-view",
                            "export-grid-pack", "import-grid", "unpack-seethrough-psd"):
            return _generation(args)
        if args.command == "validate-manifest":
            manifest = read_manifest(args.manifest)
            print(f"valid manifest ({len(manifest.layers)} layers)")
        else:
            report = run_refine_pipeline(
                args.manifest, args.out, enable_edge_refine=not args.no_edge_refine,
                enable_face_clean=not args.no_face_clean, build_psd=not args.no_psd,
                max_shift=args.max_shift, canvas_margin=args.canvas_margin, rebuild_source=args.rebuild_source,
            )
            print(f"MAE {report.mae_before:.4f} -> {report.mae_after:.4f}")
        return 0
    except ValidationError as exc:
        label = "manifest" if args.command in ("refine", "validate-manifest") else "plan"
        if args.command == "rig" or (args.command == "run" and args.rig and exc.title == "RigConfig"):
            label = "rig"
        if args.command == "qa" or exc.title == "QAConfig":
            label = "qa"
        print(f"invalid {label}:", exc, file=sys.stderr)
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        label = "refine" if args.command == "validate-manifest" else args.command
        print(f"{label} error:", exc, file=sys.stderr)
    finally:
        if reviewer is not None:
            reviewer.close()
    return 1


if __name__ == "__main__":
    sys.exit(main())
