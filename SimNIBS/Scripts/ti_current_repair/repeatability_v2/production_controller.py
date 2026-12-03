"""QOS-safe operational waves for the full repeatability-v2 campaign."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Callable

from .campaign_validation import validate_stage_outputs
from .hpc import build_sbatch_command
from .profile import OperationalProfile
from .orchestration import StageSpec, build_production_stage_plan


@dataclass(frozen=True)
class WaveJob:
    receipt_key: str
    worker_stage: str
    array_start: int
    array_end: int
    concurrency: int
    cpus: int
    memory_gb: int
    walltime: str
    depends_on: tuple[str, ...] = ()

    @property
    def task_count(self) -> int:
        return self.array_end - self.array_start + 1


@dataclass(frozen=True)
class WaveSpec:
    key: str
    validation_keys: tuple[str, ...]
    jobs: tuple[WaveJob, ...]
    attach_controller: bool = True

    @property
    def array_elements(self) -> int:
        """Largest individual array in the wave."""

        return max((job.task_count for job in self.jobs), default=0)

    @property
    def submitted_job_slots(self) -> int:
        return sum(job.task_count for job in self.jobs) + int(self.attach_controller)


@dataclass(frozen=True)
class ReceiptRow:
    stage: str
    job_id: str
    dependency: str


def _job(
    stages: dict[str, StageSpec],
    receipt_key: str,
    worker_stage: str,
    *,
    array_start: int = 0,
    array_end: int | None = None,
    depends_on: tuple[str, ...] = (),
) -> WaveJob:
    stage = stages[worker_stage]
    end = stage.task_count - 1 if array_end is None else array_end
    return WaveJob(
        receipt_key=receipt_key,
        worker_stage=worker_stage,
        array_start=array_start,
        array_end=end,
        concurrency=stage.concurrency,
        cpus=stage.cpus,
        memory_gb=stage.memory_gb,
        walltime=stage.walltime,
        depends_on=depends_on,
    )


def build_production_wave_plan() -> tuple[WaveSpec, ...]:
    """Overlay QOS-safe release waves on the unchanged scientific stage plan."""

    stages = {stage.name: stage for stage in build_production_stage_plan()}
    return (
        WaveSpec(
            key="initial_remesh",
            validation_keys=(),
            jobs=(
                _job(stages, "subject_scaffolds", "subject_scaffold_preparation"),
                _job(
                    stages,
                    "left_remesh",
                    "left_hippocampus_remesh",
                    depends_on=("subject_scaffolds",),
                ),
                _job(
                    stages,
                    "right_remesh",
                    "right_m1_remesh",
                    depends_on=("subject_scaffolds",),
                ),
            ),
        ),
        WaveSpec(
            key="remesh_extraction",
            validation_keys=("subject_scaffolds", "left_remesh", "right_remesh"),
            jobs=(
                _job(
                    stages,
                    "remesh_extract",
                    "remesh_native_extraction_validation",
                ),
            ),
        ),
        WaveSpec(
            key="fixed_simulation",
            validation_keys=("remesh_extract",),
            jobs=(
                _job(stages, "cache", "fixed_cache_preparation"),
                _job(
                    stages,
                    "left_fixed",
                    "left_hippocampus_fixed",
                    depends_on=("cache",),
                ),
                _job(
                    stages,
                    "right_fixed",
                    "right_m1_fixed",
                    depends_on=("cache",),
                ),
            ),
        ),
        WaveSpec(
            key="fixed_extraction",
            validation_keys=("cache", "left_fixed", "right_fixed"),
            jobs=(
                _job(
                    stages,
                    "final_extract",
                    "final_native_extraction_geometry_validation",
                ),
            ),
        ),
        WaveSpec(
            key="derived_qc_0000_0799",
            validation_keys=("final_extract",),
            jobs=(
                _job(
                    stages,
                    "derived_qc_0000_0799",
                    "derived_nifti_qc",
                    array_end=799,
                ),
            ),
        ),
        WaveSpec(
            key="derived_qc_0800_1599",
            validation_keys=("derived_qc_0000_0799",),
            jobs=(
                _job(
                    stages,
                    "derived_qc_0800_1599",
                    "derived_nifti_qc",
                    array_start=800,
                    array_end=1599,
                ),
            ),
        ),
        WaveSpec(
            key="final_validation",
            validation_keys=("derived_qc_0800_1599",),
            jobs=(
                _job(stages, "final_validation", "final_campaign_validation"),
            ),
            attach_controller=False,
        ),
    )


RECEIPT_HEADER = ("stage", "job_id", "dependency")


def initialize_submission_receipt(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise ValueError(f"Submission receipt already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text("\t".join(RECEIPT_HEADER) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _valid_dependency(value: str) -> bool:
    return value == "" or re.fullmatch(r"afterok:[0-9]+(?::[0-9]+)*", value) is not None


def read_submission_receipt(path: Path) -> dict[str, ReceiptRow]:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Submission receipt is missing or not a regular file: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if tuple(reader.fieldnames or ()) != RECEIPT_HEADER:
            raise ValueError(f"Submission receipt header is invalid: {path}")
        rows: dict[str, ReceiptRow] = {}
        for line_number, raw in enumerate(reader, start=2):
            stage = str(raw.get("stage", ""))
            job_id = str(raw.get("job_id", ""))
            dependency = str(raw.get("dependency", ""))
            if not stage:
                raise ValueError(f"Submission receipt has blank stage at line {line_number}")
            if stage in rows:
                raise ValueError(f"Submission receipt has duplicate stage {stage!r}")
            if not job_id.isdigit():
                raise ValueError(
                    f"Submission receipt has invalid job ID at line {line_number}"
                )
            if not _valid_dependency(dependency):
                raise ValueError(
                    f"Submission receipt has invalid dependency at line {line_number}"
                )
            rows[stage] = ReceiptRow(stage, job_id, dependency)
    return rows


def append_receipt_row(
    path: Path, *, stage: str, job_id: str, dependency: str
) -> ReceiptRow:
    rows = read_submission_receipt(path)
    if not stage:
        raise ValueError("Receipt stage must be non-empty")
    if stage in rows:
        raise ValueError(f"Submission stage is already recorded: {stage}")
    if not job_id.isdigit():
        raise ValueError(f"Invalid Slurm job ID: {job_id!r}")
    if not _valid_dependency(dependency):
        raise ValueError(f"Invalid Slurm dependency: {dependency!r}")
    row = ReceiptRow(stage, job_id, dependency)
    with path.open("a", encoding="utf-8", newline="") as handle:
        handle.write(f"{stage}\t{job_id}\t{dependency}\n")
        handle.flush()
        os.fsync(handle.fileno())
    return row


def _parse_job_id(result: subprocess.CompletedProcess[str]) -> str:
    value = result.stdout.strip().split(";", maxsplit=1)[0]
    if not value.isdigit():
        raise RuntimeError(f"sbatch returned an invalid job ID: {result.stdout!r}")
    return value


def _write_failure(
    *,
    receipt_path: Path,
    wave: WaveSpec,
    error: Exception,
    accepted: dict[str, str],
) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = receipt_path.with_name(
        f"{receipt_path.stem}.{wave.key}.failure-{stamp}.json"
    )
    detail = str(error)
    stderr = getattr(error, "stderr", None)
    if stderr:
        detail = f"{detail}\nstderr: {stderr}"
    payload = {
        "schema_version": 1,
        "status": "submission_failed",
        "wave": wave.key,
        "accepted_job_ids": accepted,
        "error": detail,
        "created_utc": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat(),
    }
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)
    return path


def submit_wave(
    *,
    wave: WaveSpec,
    receipt_path: Path,
    profile: Path,
    worker_script: Path,
    command_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, str]:
    """Submit one wave and persist every accepted job before continuing."""

    existing = read_submission_receipt(receipt_path)
    duplicate = [job.receipt_key for job in wave.jobs if job.receipt_key in existing]
    if duplicate:
        raise ValueError(f"Wave stages already recorded: {duplicate}")
    stages = {stage.name: stage for stage in build_production_stage_plan()}
    accepted: dict[str, str] = {}
    try:
        for job in wave.jobs:
            dependency_ids = tuple(
                accepted[key] if key in accepted else existing[key].job_id
                for key in job.depends_on
            )
            command = build_sbatch_command(
                stage=stages[job.worker_stage],
                worker_script=worker_script,
                dependency_job_ids=dependency_ids,
                profile=profile,
                array_start=job.array_start,
                array_end=job.array_end,
            )
            result = command_runner(
                command, check=True, capture_output=True, text=True
            )
            job_id = _parse_job_id(result)
            dependency = (
                "afterok:" + ":".join(dependency_ids) if dependency_ids else ""
            )
            append_receipt_row(
                receipt_path,
                stage=job.receipt_key,
                job_id=job_id,
                dependency=dependency,
            )
            accepted[job.receipt_key] = job_id
    except Exception as error:
        _write_failure(
            receipt_path=receipt_path,
            wave=wave,
            error=error,
            accepted=accepted,
        )
        raise
    return accepted


def advance_controller(
    *,
    profile: OperationalProfile,
    completed_wave_key: str,
    receipt_path: Path,
    release_wave: Callable[[WaveSpec], object],
) -> dict[str, object]:
    """Validate one completed wave and release exactly its successor."""

    waves = build_production_wave_plan()
    by_key = {wave.key: index for index, wave in enumerate(waves)}
    if completed_wave_key not in by_key:
        raise ValueError(f"Unknown completed wave: {completed_wave_key}")
    index = by_key[completed_wave_key]
    completed = waves[index]
    rows = read_submission_receipt(receipt_path)
    missing = [job.receipt_key for job in completed.jobs if job.receipt_key not in rows]
    if missing:
        raise ValueError(
            f"Completed wave {completed.key} lacks receipt stages: {missing}"
        )
    validations = [
        validate_stage_outputs(profile, job.receipt_key) for job in completed.jobs
    ]
    if index + 1 == len(waves):
        return {
            "status": "complete",
            "validated_wave": completed.key,
            "released_wave": None,
            "validations": validations,
        }
    following = waves[index + 1]
    duplicate = [job.receipt_key for job in following.jobs if job.receipt_key in rows]
    if duplicate:
        raise ValueError(f"Next wave is already released: {duplicate}")
    release = release_wave(following)
    return {
        "status": "released",
        "validated_wave": completed.key,
        "released_wave": following.key,
        "validations": validations,
        "release": release,
    }
