"""Command-line gates for v2 preflight, release, stage planning, and workers."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from .orchestration import (
    build_production_stage_plan,
    preflight,
    production_release_gate,
)
from .profile import load_profile, verify_profile_source_inputs
from .inventory import sha256_file


def _json(path: str) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="repeatability-v2")
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight_parser = subparsers.add_parser("preflight")
    preflight_parser.add_argument("--profile", required=True)
    preflight_parser.add_argument("--evidence", required=True)
    preflight_parser.add_argument("--output-root", required=True)
    prepare = subparsers.add_parser("prepare-campaign")
    prepare.add_argument("--staged-input-root", required=True)
    prepare.add_argument("--atlas-root", required=True)
    prepare.add_argument("--targets-csv", required=True)
    prepare.add_argument("--output-root", required=True)
    prepare.add_argument("--cache-root", required=True)
    prepare.add_argument("--historical-read-only-root", action="append", required=True)
    prepare.add_argument("--simnibs-module", required=True)
    prepare.add_argument("--profile-output", required=True)
    probe = subparsers.add_parser("probe-runtime")
    probe.add_argument("--profile", required=True)
    probe.add_argument("--evidence-output", required=True)
    probe.add_argument("--required-storage-bytes", required=True, type=int)
    validate = subparsers.add_parser("validate-campaign")
    validate.add_argument("--profile", required=True)
    recovery = subparsers.add_parser("validate-initial-recovery")
    recovery.add_argument("--profile", required=True)
    recovery.add_argument("--previous-receipt", required=True)
    release = subparsers.add_parser("release-gate")
    release.add_argument("--local-validation", required=True)
    release.add_argument("--hpc-pilot", required=True)
    subparsers.add_parser("stage-plan")
    worker = subparsers.add_parser("run-stage")
    worker.add_argument("--profile", required=True)
    worker.add_argument("--stage", required=True)
    worker.add_argument("--task-index", type=int, required=True)
    controller_defaults = Path(__file__).resolve().parent / "hpc"
    for name in (
        "initial-submit",
        "attach-controller",
        "retry-controller",
        "advance-controller",
    ):
        controller = subparsers.add_parser(name)
        controller.add_argument("--profile", required=True)
        controller.add_argument("--receipt", required=True)
        controller.add_argument("--log-root", required=True)
        controller.add_argument("--simnibs-module", required=True)
        controller.add_argument("--python-bin", default="python")
        controller.add_argument(
            "--worker-script", default=str(controller_defaults / "worker.slurm")
        )
        controller.add_argument(
            "--controller-script",
            default=str(controller_defaults / "controller.slurm"),
        )
        if name in {"retry-controller", "advance-controller"}:
            controller.add_argument("--completed-wave", required=True)
        if name == "retry-controller":
            controller.add_argument("--failed-controller-job-id", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "preflight":
        profile_path = Path(args.profile).expanduser().resolve(strict=True)
        profile = load_profile(profile_path)
        requested = Path(args.output_root).expanduser().resolve(strict=False)
        if requested != profile.output_root:
            raise ValueError("--output-root differs from the operational profile")
        if profile.cache_root.exists() or profile.cache_root.is_symlink():
            raise ValueError(
                f"V2 cache root must be new and isolated: {profile.cache_root}"
            )
        evidence = _json(args.evidence)
        if evidence.get("status") != "ready":
            raise ValueError("Runtime evidence is not ready")
        if Path(str(evidence.get("operational_profile", ""))).expanduser().resolve(
            strict=False
        ) != profile_path or evidence.get("operational_profile_sha256") != sha256_file(
            profile_path
        ):
            raise ValueError("Runtime evidence is not bound to the operational profile")
        from .campaign import current_code_commit

        if evidence.get("code_commit") != current_code_commit():
            raise ValueError(
                "Runtime evidence was generated from a different Git commit"
            )
        source_verification = verify_profile_source_inputs(profile)
        evidence["input_hashes_valid"] = source_verification["status"] == "verified"
        result = preflight(
            config=profile.study_config,
            evidence=evidence,
            output_root=requested,
        )
        result["profile_source_verification"] = source_verification
    elif args.command == "prepare-campaign":
        from .campaign import build_operational_profile

        result = build_operational_profile(
            staged_input_root=Path(args.staged_input_root),
            atlas_root=Path(args.atlas_root),
            targets_csv=Path(args.targets_csv),
            output_root=Path(args.output_root),
            cache_root=Path(args.cache_root),
            historical_read_only_roots=tuple(
                Path(value) for value in args.historical_read_only_root
            ),
            simnibs_module=args.simnibs_module,
            profile_output=Path(args.profile_output),
        )
    elif args.command == "probe-runtime":
        from .campaign import probe_runtime

        result = probe_runtime(
            profile_path=Path(args.profile),
            evidence_output=Path(args.evidence_output),
            required_storage_bytes=args.required_storage_bytes,
        )
    elif args.command == "validate-campaign":
        from .campaign_validation import validate_completed_campaign

        result = validate_completed_campaign(load_profile(Path(args.profile)))
    elif args.command == "validate-initial-recovery":
        from .production_controller import validate_initial_recovery

        result = validate_initial_recovery(
            profile_path=Path(args.profile),
            previous_receipt_path=Path(args.previous_receipt),
        )
    elif args.command == "release-gate":
        result = production_release_gate(
            local_validation=_json(args.local_validation),
            hpc_pilot=_json(args.hpc_pilot),
        )
    elif args.command == "stage-plan":
        result = {
            "schema_version": 2,
            "stages": [asdict(stage) for stage in build_production_stage_plan()],
        }
    elif args.command == "run-stage":
        from .worker import run_stage

        result = run_stage(
            profile=load_profile(Path(args.profile)),
            stage=args.stage,
            task_index=args.task_index,
        )
    else:
        from .production_controller import (
            advance_controller,
            attach_missing_controller,
            build_production_wave_plan,
            initialize_submission_receipt,
            release_wave_with_controller,
            retry_failed_controller,
            resume_campaign_submission,
        )

        profile_path = Path(args.profile).expanduser().resolve(strict=True)
        receipt_path = Path(args.receipt).expanduser().resolve(strict=False)
        log_root = Path(args.log_root).expanduser().resolve(strict=False)
        worker_script = Path(args.worker_script).expanduser().resolve(strict=True)
        controller_script = (
            Path(args.controller_script).expanduser().resolve(strict=True)
        )
        if args.simnibs_module != "SimNIBS/4.6.0-foss-2025b":
            raise ValueError("Controller commands require SimNIBS/4.6.0-foss-2025b")
        if args.command == "initial-submit":
            initialize_submission_receipt(receipt_path)
            result = release_wave_with_controller(
                wave=build_production_wave_plan()[0],
                receipt_path=receipt_path,
                profile_path=profile_path,
                worker_script=worker_script,
                controller_script=controller_script,
                log_root=log_root,
                simnibs_module=args.simnibs_module,
                python_bin=args.python_bin,
            )
        elif args.command == "attach-controller":
            result = resume_campaign_submission(
                receipt_path=receipt_path,
                attach_controller=lambda wave: attach_missing_controller(
                    receipt_path=receipt_path,
                    profile_path=profile_path,
                    controller_script=controller_script,
                    log_root=log_root,
                    simnibs_module=args.simnibs_module,
                    python_bin=args.python_bin,
                    worker_script=worker_script,
                ),
                release_wave=lambda wave: release_wave_with_controller(
                    wave=wave,
                    receipt_path=receipt_path,
                    profile_path=profile_path,
                    worker_script=worker_script,
                    controller_script=controller_script,
                    log_root=log_root,
                    simnibs_module=args.simnibs_module,
                    python_bin=args.python_bin,
                ),
            )
        elif args.command == "retry-controller":
            result = retry_failed_controller(
                receipt_path=receipt_path,
                profile_path=profile_path,
                controller_script=controller_script,
                log_root=log_root,
                simnibs_module=args.simnibs_module,
                python_bin=args.python_bin,
                completed_wave_key=args.completed_wave,
                failed_controller_job_id=args.failed_controller_job_id,
                worker_script=worker_script,
            )
        else:
            profile = load_profile(profile_path)
            result = advance_controller(
                profile=profile,
                completed_wave_key=args.completed_wave,
                receipt_path=receipt_path,
                release_wave=lambda wave: release_wave_with_controller(
                    wave=wave,
                    receipt_path=receipt_path,
                    profile_path=profile_path,
                    worker_script=worker_script,
                    controller_script=controller_script,
                    log_root=log_root,
                    simnibs_module=args.simnibs_module,
                    python_bin=args.python_bin,
                ),
            )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0
