import argparse
import sys

import cv2
from pydantic import ValidationError

from .orchestrator.pipeline import read_manifest, run_refine_pipeline


def main(argv=None):
    parser = argparse.ArgumentParser(prog="wt-live2d", description="Offline Live2D layer refinement")
    commands = parser.add_subparsers(required=True, dest="command")
    validate = commands.add_parser("validate-manifest", help="validate manifest schema and layer IDs")
    refine = commands.add_parser("refine", help="align, restore, clean and export layers")
    for command in (validate, refine):
        command.add_argument("--manifest", required=True)
    refine.add_argument("--out", required=True)
    refine.add_argument("--no-edge-refine", action="store_true")
    refine.add_argument("--no-face-clean", action="store_true")
    refine.add_argument("--no-psd", action="store_true")
    refine.add_argument("--max-shift", type=int)
    args = parser.parse_args(argv)
    try:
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
        print("invalid manifest:", exc, file=sys.stderr)
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        print("refine error:", exc, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
