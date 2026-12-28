import argparse
import json
from pathlib import Path
import sys

from .study import Study, describe, preflight


def main():
    parser = argparse.ArgumentParser(description="IXI defacing study")
    parser.add_argument(
        "command",
        choices=[
            "describe",
            "preflight",
            "prepare",
            "submit",
            "status",
            "resume",
            "validate",
            "analyse",
            "worker",
            "controller",
        ],
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument(
        "--deface-only",
        action="store_true",
        help="Prepare both head positions and all five defacers without a local atlas",
    )
    parser.add_argument(
        "--stanage",
        action="store_true",
        help="Check the transferred study and Stanage runtime",
    )
    parser.add_argument("--wave")
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.command == "describe":
        print(json.dumps(describe(), indent=2))
        return 0
    if not args.data_root:
        parser.error("--data-root is required")
    if args.deface_only and (
        args.stanage or args.command not in ("preflight", "prepare")
    ):
        parser.error("--deface-only is for local preflight and preparation")
    try:
        study = Study(args.data_root)
        if args.command == "preflight":
            report = preflight(
                study, stanage=args.stanage, deface_only=args.deface_only
            )
        elif args.command == "prepare":
            from .preparation import prepare

            report = prepare(study, deface_only=args.deface_only)
        elif args.command == "analyse":
            from .analysis import analyse

            report = analyse(study)
        elif args.command in ("worker", "validate", "status"):
            from .execution import run_task, validate, status

            if args.command == "worker":
                report = run_task(study, args.wave, args.index)
            else:
                report = (
                    validate(study) if args.command == "validate" else status(study)
                )
        else:
            from .launcher import launch

            report = launch(study, args.command, args.wave)
        print(json.dumps(report, indent=2))
        return int(not report.get("ready", report.get("complete", True)))
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"IXI {args.command} failed - {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
