import argparse
import os
from pathlib import Path
import sys

import cv2
from pydantic import ValidationError

from .orchestrator.pipeline import (
    read_manifest, run_end_to_end_pipeline, run_refine_pipeline, run_split_stage,
)


def _generation(args):
    from .schema.split import SplitPlan
    from .splitters.base import write_json
    from .splitters.gemini_client import GoogleGenAIAdapter
    from .splitters.nb3_splitter import IMAGE_MODEL, PLANNER_MODEL, plan_with_gemini

    planner = os.getenv("GEMINI_PLANNER_MODEL") or PLANNER_MODEL
    model = os.getenv("GEMINI_IMAGE_MODEL") or IMAGE_MODEL
    root = Path(args.out)
    if args.command == "plan":
        client = GoogleGenAIAdapter() if args.mode == "dynamic" else None
        plan = plan_with_gemini(client, args.image, mode=args.mode, intent=args.intent,
                                planner_model=planner)
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / "plan.json", plan.model_dump())
        print(root / "plan.json")
    elif args.command == "split":
        plan = SplitPlan.model_validate_json(Path(args.plan).read_bytes())
        client = GoogleGenAIAdapter() if args.backend == "nb3" or args.nine_view else None
        ids = [key.strip() for key in args.layers.split(",")] if args.layers is not None else None
        report = run_split_stage(
            client, args.image, plan, root, backend=args.backend, nine_view=args.nine_view,
            native_alpha=not args.chroma_fallback, layer_ids=ids, force=args.force, image_model=model)
        print(report.model_dump_json(indent=2))
        return int(bool(report.failed_layers))
    else:
        report = run_end_to_end_pipeline(
            args.image, root, mode=args.mode, intent=args.intent, apose=args.apose,
            nine_view=args.nine_view, native_alpha=not args.chroma_fallback,
            planner_model=planner, image_model=model, build_psd=not args.no_psd,
            enable_edge_refine=not args.no_edge_refine, enable_face_clean=not args.no_face_clean,
            max_shift=args.max_shift)
        print(f"MAE {report.mae_before:.4f} -> {report.mae_after:.4f}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="wt-live2d", description="Live2D split and refinement")
    commands = parser.add_subparsers(required=True, dest="command")
    validate = commands.add_parser("validate-manifest", help="validate manifest schema and layer IDs")
    refine = commands.add_parser("refine", help="align, restore, clean and export layers")
    for command in (validate, refine):
        command.add_argument("--manifest", required=True)
    plan = commands.add_parser("plan", help="prepare an offline preset or dynamic split plan")
    split = commands.add_parser("split", help="generate layers and a manifest")
    run = commands.add_parser("run", help="plan, split, refine and export")
    for command in (refine, plan, split, run):
        command.add_argument("--out", required=True)
    for command in (plan, split, run):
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
    split.add_argument("--plan", required=True)
    split.add_argument("--backend", choices=("nb3", "seethrough"), default="nb3")
    split.add_argument("--layers")
    split.add_argument("--force", action="store_true")
    run.add_argument("--apose", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command in ("plan", "split", "run"):
            return _generation(args)
        if args.command == "validate-manifest":
            manifest = read_manifest(args.manifest)
            print(f"valid manifest ({len(manifest.layers)} layers)")
        else:
            report = run_refine_pipeline(
                args.manifest, args.out, enable_edge_refine=not args.no_edge_refine,
                enable_face_clean=not args.no_face_clean, build_psd=not args.no_psd,
                max_shift=args.max_shift,
            )
            print(f"MAE {report.mae_before:.4f} -> {report.mae_after:.4f}")
        return 0
    except ValidationError as exc:
        label = "manifest" if args.command in ("refine", "validate-manifest") else "plan"
        print(f"invalid {label}:", exc, file=sys.stderr)
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        label = "refine" if args.command == "validate-manifest" else args.command
        print(f"{label} error:", exc, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
