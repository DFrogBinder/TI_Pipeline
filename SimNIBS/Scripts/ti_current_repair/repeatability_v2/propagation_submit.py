"""Guarded Slurm submission plans for user-operated propagation campaigns."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
from typing import Callable

from .inventory import sha256_file
from .propagation_campaign import implementation_sha256
from .propagation_config import PropagationConfig


HPC_ROOT = Path(__file__).resolve().parent / "propagation_hpc"


def _ready_preflight(config: PropagationConfig) -> dict[str, object]:
    path = config.output.preflight_summary
    if not path.is_file() or path.is_symlink():
        raise ValueError("Propagation preflight has not been written")
    payload = json.loads(path.read_text(encoding="utf-8"))
    owner_path = config.output.root / "campaign" / "owner.json"
    if (
        payload.get("status") != "ready"
        or payload.get("config_sha256") != config.sha256
        or payload.get("implementation_sha256") != implementation_sha256()
        or payload.get("meshes") != config.execution.expected_meshes
        or payload.get("simulations") != config.execution.expected_simulations
        or payload.get("component_solves")
        != config.execution.expected_simulations * 2
        or payload.get("owner_receipt") != str(owner_path)
        or not owner_path.is_file()
        or owner_path.is_symlink()
        or payload.get("owner_receipt_sha256") != sha256_file(owner_path)
    ):
        raise ValueError("Propagation preflight is stale or has the wrong scope")
    return payload


def _base_export(config: PropagationConfig) -> str:
    pipeline_root = Path(__file__).resolve().parents[2]
    return ",".join(
        (
            "ALL",
            f"TI_PROPAGATION_CONFIG={config.source_path}",
            f"TI_PROPAGATION_PIPELINE_DIR={pipeline_root}",
            f"TI_PROPAGATION_SIMNIBS_MODULE={config.software.module}",
            f"TI_PROPAGATION_PYTHON={config.software.python}",
        )
    )


def _vectors(
    config: PropagationConfig,
    *,
    mode: str,
    sbatch_bin: str,
    simulation_dependency: str | None = None,
    extraction_dependency: str | None = None,
) -> list[list[str]]:
    if mode not in {"pilot", "full"}:
        raise ValueError("Submission mode must be pilot or full")
    if not sbatch_bin.strip():
        raise ValueError("sbatch_bin must be non-empty")
    count = config.execution.expected_simulations
    array = "0" if mode == "pilot" else f"0-{count - 1}%{config.execution.max_concurrent}"
    logs = config.output.root / "logs"
    common = [
        sbatch_bin,
        "--parsable",
        f"--partition={config.execution.partition}",
        f"--cpus-per-task={config.execution.cpus_per_task}",
        f"--mem={config.execution.memory}",
        f"--time={config.execution.time_limit}",
    ]
    suffix = "pilot" if mode == "pilot" else "full"
    simulation = [
        *common,
        f"--job-name=uncorrected_charm_sim_{suffix}",
        f"--array={array}",
        f"--output={logs}/simulate-%A_%a.out",
        f"--error={logs}/simulate-%A_%a.err",
        f"--export={_base_export(config)}",
        str(HPC_ROOT / "simulate_array.slurm"),
    ]
    simulation_job = simulation_dependency or "${SIMULATION_JOB_ID}"
    extraction = [
        *common,
        f"--job-name=uncorrected_charm_extract_{suffix}",
        f"--array={array}",
        f"--dependency=afterok:{simulation_job}",
        f"--output={logs}/extract-%A_%a.out",
        f"--error={logs}/extract-%A_%a.err",
        f"--export={_base_export(config)}",
        str(HPC_ROOT / "extract_array.slurm"),
    ]
    commands = [simulation, extraction]
    if mode == "full":
        extraction_job = extraction_dependency or "${EXTRACTION_JOB_ID}"
        commands.append(
            [
                *common,
                "--job-name=uncorrected_charm_analysis",
                f"--dependency=afterok:{extraction_job}",
                f"--output={logs}/collect-analyse-%j.out",
                f"--error={logs}/collect-analyse-%j.err",
                f"--export={_base_export(config)}",
                str(HPC_ROOT / "collect_analyse.slurm"),
            ]
        )
    return commands


def build_submission_plan(
    config: PropagationConfig, *, mode: str, sbatch_bin: str = "sbatch"
) -> dict[str, object]:
    _ready_preflight(config)
    vectors = _vectors(config, mode=mode, sbatch_bin=sbatch_bin)
    array = (
        "0"
        if mode == "pilot"
        else f"0-{config.execution.expected_simulations - 1}%{config.execution.max_concurrent}"
    )
    return {
        "schema_version": 1,
        "status": "dry_run",
        "submitted": False,
        "campaign_id": config.campaign_id,
        "config_sha256": config.sha256,
        "mode": mode,
        "meshes": config.execution.expected_meshes,
        "simulations": config.execution.expected_simulations,
        "component_solves": config.execution.expected_simulations * 2,
        "simulation_array": array,
        "extraction_array": array,
        "collect_and_analyse": mode == "full",
        "commands": [shlex.join(command) for command in vectors],
    }


def _job_id(result: subprocess.CompletedProcess[str]) -> str:
    value = result.stdout.strip().split(";", maxsplit=1)[0]
    if not value.isdigit():
        raise RuntimeError(f"sbatch returned an invalid job ID: {result.stdout!r}")
    return value


def _write_receipt(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def submit_propagation(
    config: PropagationConfig,
    *,
    mode: str,
    submit: bool = False,
    sbatch_bin: str = "sbatch",
    command_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, object]:
    plan = build_submission_plan(config, mode=mode, sbatch_bin=sbatch_bin)
    if not submit:
        return plan
    receipt_path = config.output.root / "campaign" / f"{mode}_submission_receipt.json"
    if receipt_path.exists() or receipt_path.is_symlink():
        raise ValueError(f"Refusing duplicate {mode} submission: {receipt_path}")
    (config.output.root / "logs").mkdir(parents=True, exist_ok=True)
    progress: dict[str, object] = {
        **plan,
        "status": "submitting",
        "submitted": False,
        "submission_started_at": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat(),
        "job_ids": {},
        "commands": [],
        "submitted_commands": 0,
    }
    _write_receipt(receipt_path, progress)
    job_ids: dict[str, str] = {}
    submitted_commands: list[list[str]] = []
    try:
        simulation_command = _vectors(config, mode=mode, sbatch_bin=sbatch_bin)[0]
        simulation_result = command_runner(
            simulation_command, check=True, capture_output=True, text=True
        )
        simulation_job = _job_id(simulation_result)
        job_ids["simulation"] = simulation_job
        submitted_commands.append(simulation_command)
        progress.update(
            {
                "job_ids": dict(job_ids),
                "commands": [
                    shlex.join(command) for command in submitted_commands
                ],
                "submitted_commands": len(submitted_commands),
            }
        )
        _write_receipt(receipt_path, progress)
        extraction_command = _vectors(
            config,
            mode=mode,
            sbatch_bin=sbatch_bin,
            simulation_dependency=simulation_job,
        )[1]
        extraction_result = command_runner(
            extraction_command, check=True, capture_output=True, text=True
        )
        extraction_job = _job_id(extraction_result)
        job_ids["extraction"] = extraction_job
        submitted_commands.append(extraction_command)
        progress.update(
            {
                "job_ids": dict(job_ids),
                "commands": [
                    shlex.join(command) for command in submitted_commands
                ],
                "submitted_commands": len(submitted_commands),
            }
        )
        _write_receipt(receipt_path, progress)
        if mode == "full":
            final_command = _vectors(
                config,
                mode=mode,
                sbatch_bin=sbatch_bin,
                simulation_dependency=simulation_job,
                extraction_dependency=extraction_job,
            )[2]
            final_result = command_runner(
                final_command, check=True, capture_output=True, text=True
            )
            job_ids["collect_and_analyse"] = _job_id(final_result)
            submitted_commands.append(final_command)
        receipt = {
            **plan,
            "status": "submitted",
            "submitted": True,
            "submitted_at": datetime.now(timezone.utc)
            .replace(microsecond=0)
            .isoformat(),
            "job_ids": job_ids,
            "commands": [shlex.join(command) for command in submitted_commands],
            "submitted_commands": len(submitted_commands),
        }
        _write_receipt(receipt_path, receipt)
    except Exception as error:
        progress.update(
            {
                "status": "submission_failed",
                "submitted": False,
                "failed_at": datetime.now(timezone.utc)
                .replace(microsecond=0)
                .isoformat(),
                "error": str(error),
                "job_ids": dict(job_ids),
                "commands": [
                    shlex.join(command) for command in submitted_commands
                ],
                "submitted_commands": len(submitted_commands),
            }
        )
        _write_receipt(receipt_path, progress)
        raise
    return receipt
