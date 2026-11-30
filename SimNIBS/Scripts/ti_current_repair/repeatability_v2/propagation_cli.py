"""CLI for the uncorrected-CHARM existing-mesh propagation experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .propagation_analysis import (
    analyse_paired_propagation,
    collect_propagation,
    extract_propagation_task,
)
from .propagation_campaign import (
    preflight_propagation,
    read_propagation_tasks,
    run_propagation_task,
)
from .propagation_config import load_propagation_config
from .propagation_submit import submit_propagation
from .inventory import sha256_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in (
        "describe",
        "preflight",
        "simulate-task",
        "extract-task",
        "collect",
        "analyse",
        "validate",
        "submit",
    ):
        child = commands.add_parser(name)
        child.add_argument("--config", type=Path, required=True)
        if name in {"simulate-task", "extract-task"}:
            child.add_argument("--task-index", type=int, required=True)
        if name == "preflight":
            child.add_argument("--no-write", action="store_true")
        if name == "submit":
            child.add_argument("--mode", choices=("pilot", "full"), default="full")
            child.add_argument("--submit", action="store_true")
            child.add_argument("--sbatch-bin", default="sbatch")
        if name == "validate":
            child.add_argument("--pilot", action="store_true")
    return parser


def _describe(config) -> dict[str, object]:
    return {
        "schema_version": config.schema_version,
        "campaign_id": config.campaign_id,
        "config_path": str(config.source_path),
        "config_sha256": config.sha256,
        "subjects": list(config.subjects),
        "targets": [
            {"name": target.name, "montage_preset": target.montage_preset}
            for target in config.targets
        ],
        "meshes": config.execution.expected_meshes,
        "simulations": config.execution.expected_simulations,
        "component_solves": config.execution.expected_simulations * 2,
        "simnibs_version": config.software.expected_version,
        "simnibs_module": config.software.module,
        "output_root": str(config.output.root),
        "submission_gated": True,
        "dry_run_default": True,
        "interpretation": "paired_uncorrected_vs_corrected_segmentation_mesh_sensitivity",
        "independent_segmentation_repeatability": False,
    }


def _hash_record_is_valid(record: object, *, root: Path) -> bool:
    if not isinstance(record, dict):
        return False
    raw_path = Path(str(record.get("path", "")))
    candidate = raw_path if raw_path.is_absolute() else root / raw_path
    resolved = candidate.resolve(strict=False)
    if candidate.is_symlink() or not resolved.is_relative_to(
        root.resolve(strict=False)
    ):
        return False
    return (
        resolved.is_file()
        and sha256_file(resolved) == record.get("sha256")
    )


def _load_if_complete(
    path: Path,
    expected: dict[str, object],
    *,
    record_groups: dict[str, int] | None = None,
    record_fields: tuple[str, ...] = (),
    verify_sources: bool = False,
) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict) or not all(
        payload.get(key) == value for key, value in expected.items()
    ):
        return False
    root = path.parent
    for key, expected_count in (record_groups or {}).items():
        records = payload.get(key)
        if isinstance(records, list):
            values = records
        elif isinstance(records, dict):
            values = list(records.values())
        else:
            return False
        if len(values) != expected_count or not all(
            _hash_record_is_valid(record, root=root) for record in values
        ):
            return False
    if not all(
        _hash_record_is_valid(payload.get(field), root=root)
        for field in record_fields
    ):
        return False
    if verify_sources:
        sources = payload.get("sources")
        if not isinstance(sources, dict) or not sources:
            return False
        for raw_path, expected_hash in sources.items():
            source = Path(str(raw_path))
            if (
                not source.is_absolute()
                or not source.is_file()
                or source.is_symlink()
                or sha256_file(source) != expected_hash
            ):
                return False
    return True


def _validate(config, *, pilot: bool = False) -> dict[str, object]:
    tasks = read_propagation_tasks(config.output.task_manifest)
    selected = tasks[:1] if pilot else tasks
    simulated = sum(
        _load_if_complete(
            task.task_root / "task_manifest.json",
            {
                "status": "complete",
                "subject": task.subject_id,
                "target": task.target,
                "condition": "uncorrected_segmentation_mesh",
                "source_head_mesh_sha256": task.mesh_sha256,
                "simnibs_version": config.software.expected_version,
            },
            record_groups={"outputs": 5},
        )
        for task in selected
    )
    extracted = sum(
        _load_if_complete(
            task.task_root / "_native_metrics/extraction_receipt.json",
            {
                "status": "complete",
                "subject": task.subject_id,
                "target": task.target,
                "outcome_rows": 3,
                "geometry_rows": 2,
            },
            record_groups={"tables": 4},
        )
        for task in selected
    )
    collection = config.output.root / "collected/collection_receipt.json"
    analysis = config.output.root / "analysis/analysis_manifest.json"
    collection_complete = _load_if_complete(
        collection,
        {
            "status": "complete",
            "config_sha256": config.sha256,
            "source_simulations": config.execution.expected_simulations,
            "outcome_rows": config.execution.expected_simulations * 3,
            "geometry_rows": config.execution.expected_simulations * 2,
        },
        record_groups={"tables": len(config.targets) * 3},
        record_fields=("geometry_audit",),
    )
    analysis_complete = _load_if_complete(
        analysis,
        {
            "status": "complete",
            "config_sha256": config.sha256,
            "paired_rows": config.execution.expected_simulations * 3,
            "summary_rows": len(config.targets) * 3,
        },
        record_groups={"outputs": 2},
        verify_sources=True,
    )
    expected = len(selected)
    complete = simulated == expected and extracted == expected
    if not pilot:
        complete = (
            complete
            and len(tasks) == config.execution.expected_simulations
            and collection_complete
            and analysis_complete
        )
    return {
        "status": "complete" if complete else "incomplete",
        "mode": "pilot" if pilot else "full",
        "tasks": expected,
        "simulated": simulated,
        "extracted": extracted,
        "collection_complete": collection_complete,
        "analysis_complete": analysis_complete,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    try:
        config = load_propagation_config(args.config)
        if args.command == "describe":
            result = _describe(config)
        elif args.command == "preflight":
            result = preflight_propagation(config, write=not args.no_write)
        elif args.command == "simulate-task":
            result = run_propagation_task(config, args.task_index)
        elif args.command == "extract-task":
            result = extract_propagation_task(config, args.task_index)
        elif args.command == "collect":
            result = collect_propagation(config)
        elif args.command == "analyse":
            result = analyse_paired_propagation(config)
        elif args.command == "validate":
            result = _validate(config, pilot=args.pilot)
        else:
            result = submit_propagation(
                config,
                mode=args.mode,
                submit=args.submit,
                sbatch_bin=args.sbatch_bin,
            )
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return 2 if result.get("status") in {"blocked", "incomplete"} else 0
    except (OSError, ValueError, RuntimeError, IndexError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
