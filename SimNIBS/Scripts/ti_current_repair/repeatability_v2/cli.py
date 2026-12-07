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
    _add_v3_fixed_parser(subparsers)
    return parser


def _add_v3_fixed_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    v3 = subparsers.add_parser(
        "v3-fixed",
        help="guarded SimNIBS 3.2.6 exact fixed-geometry campaign",
    )
    actions = v3.add_subparsers(dest="v3_command", required=True)
    prepare = actions.add_parser("prepare-profile")
    prepare.add_argument("--dataset-root", required=True)
    prepare.add_argument("--selection-receipt", required=True)
    prepare.add_argument("--atlas-root", required=True)
    prepare.add_argument("--cache-root", required=True)
    prepare.add_argument("--output-root", required=True)
    prepare.add_argument("--campaign-root", required=True)
    prepare.add_argument("--log-root", required=True)
    prepare.add_argument("--profile-output", required=True)
    probe = actions.add_parser("probe-runtime")
    probe.add_argument("--profile", required=True)
    probe.add_argument("--evidence-output", required=True)
    probe.add_argument("--required-storage-bytes", required=True, type=int)
    preflight_parser = actions.add_parser("preflight")
    preflight_parser.add_argument("--profile", required=True)
    preflight_parser.add_argument("--evidence", required=True)
    worker = actions.add_parser("run-stage")
    worker.add_argument("--profile", required=True)
    worker.add_argument("--stage", required=True)
    worker.add_argument("--task-index", required=True, type=int)
    worker.add_argument("--allow-invalid-recovery", action="store_true")
    validate = actions.add_parser("validate-campaign")
    validate.add_argument("--profile", required=True)
    defaults = Path(__file__).resolve().parent / "v3_fixed_hpc"
    for name in (
        "initial-submit",
        "resume",
        "retry-controller",
        "advance-controller",
    ):
        controller = actions.add_parser(name)
        controller.add_argument("--profile", required=True)
        controller.add_argument("--receipt", required=True)
        controller.add_argument("--log-root", required=True)
        controller.add_argument("--python-bin", default="python")
        controller.add_argument(
            "--worker-script", default=str(defaults / "worker.slurm")
        )
        controller.add_argument(
            "--controller-script", default=str(defaults / "controller.slurm")
        )
        if name in {"retry-controller", "advance-controller"}:
            controller.add_argument("--completed-wave", required=True)
        if name == "retry-controller":
            controller.add_argument("--failed-controller-job-id", required=True)
        if name == "resume":
            controller.add_argument(
                "--recover-stage",
                choices=(
                    "cache_preparation",
                    "fixed_simulation",
                    "native_extraction",
                    "final_validation",
                ),
            )
            controller.add_argument("--failed-controller-job-id")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "v3-fixed":
        result = _v3_fixed_main(args)
    elif args.command == "preflight":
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


def _v3_fixed_main(args: argparse.Namespace) -> dict[str, object]:
    from .v3_fixed_production import (
        advance_v3_controller,
        build_v3_fixed_profile_file,
        initial_v3_submission,
        preflight_v3_fixed_campaign,
        probe_v3_fixed_runtime,
        recover_v3_stage,
        resume_v3_submission,
        retry_v3_controller,
        run_v3_stage,
        validate_v3_completed_campaign,
    )
    from .v3_fixed_profile import load_v3_fixed_profile

    command = args.v3_command
    if command == "prepare-profile":
        return build_v3_fixed_profile_file(
            dataset_root=Path(args.dataset_root),
            selection_receipt=Path(args.selection_receipt),
            atlas_root=Path(args.atlas_root),
            cache_root=Path(args.cache_root),
            output_root=Path(args.output_root),
            campaign_root=Path(args.campaign_root),
            log_root=Path(args.log_root),
            profile_output=Path(args.profile_output),
        )
    profile_path = Path(args.profile).expanduser().resolve(strict=True)
    if command == "probe-runtime":
        return probe_v3_fixed_runtime(
            profile_path=profile_path,
            evidence_output=Path(args.evidence_output).expanduser().resolve(
                strict=False
            ),
            required_storage_bytes=args.required_storage_bytes,
        )
    if command == "preflight":
        defaults = Path(__file__).resolve().parent / "v3_fixed_hpc"
        return preflight_v3_fixed_campaign(
            profile_path=profile_path,
            evidence_path=Path(args.evidence).expanduser().resolve(strict=True),
            worker_script=defaults / "worker.slurm",
            controller_script=defaults / "controller.slurm",
        )
    profile = load_v3_fixed_profile(
        profile_path, require_new_roots=False
    )
    if command == "run-stage":
        return run_v3_stage(
            profile,
            args.stage,
            args.task_index,
            allow_invalid_recovery=args.allow_invalid_recovery,
        )
    if command == "validate-campaign":
        return validate_v3_completed_campaign(profile)

    receipt = Path(args.receipt).expanduser().resolve(strict=False)
    log_root = Path(args.log_root).expanduser().resolve(strict=False)
    worker_script = Path(args.worker_script).expanduser().resolve(strict=True)
    controller_script = Path(args.controller_script).expanduser().resolve(strict=True)
    expected_receipt = profile.campaign_root / "submitted_job_ids.tsv"
    if receipt != expected_receipt or log_root != profile.log_root:
        raise ValueError(
            "V3 receipt or log root differs from the operational profile"
        )
    common = {
        "receipt_path": receipt,
        "profile_path": profile_path,
        "worker_script": worker_script,
        "controller_script": controller_script,
        "log_root": log_root,
        "python_bin": args.python_bin,
    }
    if command == "initial-submit":
        return initial_v3_submission(**common)
    if command == "resume":
        if args.recover_stage:
            return recover_v3_stage(
                profile=profile,
                stage=args.recover_stage,
                failed_controller_job_id=args.failed_controller_job_id,
                **common,
            )
        return resume_v3_submission(**common)
    if command == "retry-controller":
        return retry_v3_controller(
            **common,
            completed_wave_key=args.completed_wave,
            failed_controller_job_id=args.failed_controller_job_id,
        )
    return advance_v3_controller(
        profile=profile,
        completed_wave_key=args.completed_wave,
        **common,
    )
