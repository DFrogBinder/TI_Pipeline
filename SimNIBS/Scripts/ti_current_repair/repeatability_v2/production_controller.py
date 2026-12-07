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
    array_indices: tuple[int, ...] | None = None

    @property
    def task_count(self) -> int:
        if self.array_indices is not None:
            return len(self.array_indices)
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


@dataclass(frozen=True)
class ControllerContract:
    simnibs_module: str
    expected_version: str
    environment_prefix: str
    job_name_prefix: str

    def __post_init__(self) -> None:
        if not self.simnibs_module or not self.expected_version:
            raise ValueError("Controller SimNIBS contract cannot be blank")
        if re.fullmatch(r"[A-Z][A-Z0-9_]*", self.environment_prefix) is None:
            raise ValueError("Controller environment prefix is invalid")
        if re.fullmatch(r"[A-Za-z0-9_-]+", self.job_name_prefix) is None:
            raise ValueError("Controller job-name prefix is invalid")


DEFAULT_CONTROLLER_CONTRACT = ControllerContract(
    simnibs_module="SimNIBS/4.6.0-foss-2025b",
    expected_version="4.6.0",
    environment_prefix="V2",
    job_name_prefix="repv2",
)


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
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write("\t".join(RECEIPT_HEADER) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as error:
        raise ValueError(f"Submission receipt already exists: {path}") from error


def validate_initial_recovery(
    *, profile_path: Path, previous_receipt_path: Path
) -> dict[str, object]:
    """Bind an initial-wave recovery to an existing campaign and receipt."""

    from .profile import load_profile

    profile_candidate = profile_path.expanduser()
    receipt_candidate = previous_receipt_path.expanduser()
    if profile_candidate.is_symlink():
        raise ValueError(f"Operational profile cannot be a symbolic link: {profile_candidate}")
    if receipt_candidate.is_symlink():
        raise ValueError(f"Previous receipt cannot be a symbolic link: {receipt_candidate}")
    profile_resolved = profile_candidate.resolve(strict=True)
    receipt_resolved = receipt_candidate.resolve(strict=True)
    if not profile_resolved.is_file():
        raise ValueError(f"Operational profile is not a regular file: {profile_resolved}")
    if not receipt_resolved.is_file():
        raise ValueError(f"Previous receipt is not a regular file: {receipt_resolved}")
    if receipt_resolved.parent != profile_resolved.parent:
        raise ValueError(
            "Previous receipt and operational profile must share the campaign directory"
        )

    rows = read_submission_receipt(receipt_resolved)
    required_stages = ("subject_scaffolds", "left_remesh", "right_remesh")
    missing = [stage for stage in required_stages if stage not in rows]
    if missing:
        raise ValueError(f"Previous receipt lacks initial-wave stages: {missing}")

    profile = load_profile(profile_resolved)
    for root, label in (
        (profile.output_root, "output_root"),
        (profile.cache_root, "cache_root"),
    ):
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"Recovery {label} is missing or unsafe: {root}")

    scaffold_evidence = any(
        (profile.cache_root / "_subject_scaffolds" / subject / "attempts").is_dir()
        for subject in profile.study_config.subjects
    )
    remesh_evidence = any(
        (profile.output_root / subject / target / "remesh").is_dir()
        for subject in profile.study_config.subjects
        for target in profile.study_config.targets
    )
    if not scaffold_evidence or not remesh_evidence:
        raise ValueError(
            "Recovery roots do not contain initial-wave attempt evidence for this profile"
        )

    return {
        "status": "ready",
        "profile": str(profile_resolved),
        "previous_receipt": str(receipt_resolved),
        "initial_wave_receipt_stages": list(required_stages),
        "output_root": str(profile.output_root),
        "cache_root": str(profile.cache_root),
    }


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
    log_root: Path | None = None,
    command_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    stage_plan: tuple[StageSpec, ...] | None = None,
    sbatch_options: dict[str, object] | None = None,
) -> dict[str, str]:
    """Submit one wave and persist every accepted job before continuing."""

    existing = read_submission_receipt(receipt_path)
    stages = {
        stage.name: stage
        for stage in (stage_plan or build_production_stage_plan())
    }
    accepted: dict[str, str] = {
        job.receipt_key: existing[job.receipt_key].job_id
        for job in wave.jobs
        if job.receipt_key in existing
    }
    try:
        for job in wave.jobs:
            dependency_ids = tuple(
                accepted[key] if key in accepted else existing[key].job_id
                for key in job.depends_on
            )
            dependency = (
                "afterok:" + ":".join(dependency_ids) if dependency_ids else ""
            )
            if job.receipt_key in existing:
                if existing[job.receipt_key].dependency != dependency:
                    raise ValueError(
                        f"Recorded dependency differs for {job.receipt_key}: "
                        f"{existing[job.receipt_key].dependency!r} != {dependency!r}"
                    )
                continue
            array_options: dict[str, object] = {}
            if job.array_indices is not None:
                array_options["array_indices"] = job.array_indices
            else:
                array_options.update(
                    array_start=job.array_start,
                    array_end=job.array_end,
                )
            command = build_sbatch_command(
                stage=stages[job.worker_stage],
                worker_script=worker_script,
                dependency_job_ids=dependency_ids,
                profile=profile,
                log_root=log_root,
                **array_options,
                **(sbatch_options or {}),
            )
            result = command_runner(
                command, check=True, capture_output=True, text=True
            )
            job_id = _parse_job_id(result)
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


def _controller_receipt_key(wave: WaveSpec) -> str:
    return f"controller_after_{wave.key}"


def _wave_receipt_keys(wave: WaveSpec) -> tuple[str, ...]:
    keys = tuple(job.receipt_key for job in wave.jobs)
    if wave.attach_controller:
        return (*keys, _controller_receipt_key(wave))
    return keys


def build_controller_command(
    *,
    wave: WaveSpec,
    receipt_path: Path,
    profile_path: Path,
    controller_script: Path,
    log_root: Path,
    simnibs_module: str,
    python_bin: str,
    dependency_job_ids: tuple[str, ...],
    worker_script: Path | None = None,
    contract: ControllerContract = DEFAULT_CONTROLLER_CONTRACT,
) -> list[str]:
    if simnibs_module != contract.simnibs_module:
        raise ValueError(f"Controller requires {contract.simnibs_module}")
    if any(not value.isdigit() for value in dependency_job_ids):
        raise ValueError("Controller dependencies must be numeric Slurm job IDs")
    controller_path = controller_script.resolve()
    worker_path = (
        worker_script.resolve()
        if worker_script is not None
        else controller_path.with_name("worker.slurm")
    )
    prefix = contract.environment_prefix
    exported = {
        f"{prefix}_PROFILE": str(profile_path.resolve()),
        f"{prefix}_SUBMISSION_RECEIPT": str(receipt_path.resolve()),
        f"{prefix}_COMPLETED_WAVE": wave.key,
        f"{prefix}_LOG_ROOT": str(log_root.resolve()),
        f"{prefix}_PIPELINE_DIR": str(Path(__file__).resolve().parents[2]),
        f"{prefix}_WORKER_SCRIPT": str(worker_path),
        f"{prefix}_CONTROLLER_SCRIPT": str(controller_path),
        "SIMNIBS_MODULE": simnibs_module,
        "EXPECTED_SIMNIBS_VERSION": contract.expected_version,
        "PYTHON_BIN": python_bin,
    }
    if any("," in value for value in exported.values()):
        raise ValueError("Slurm export values cannot contain commas")
    command = [
        "sbatch",
        "--parsable",
        "--partition=sheffield",
        "--cpus-per-task=1",
        "--mem=8G",
        "--time=02:00:00",
        f"--job-name={contract.job_name_prefix}-controller-{wave.key}",
        f"--output={log_root.resolve()}/{contract.job_name_prefix}-controller-%j.out",
        f"--error={log_root.resolve()}/{contract.job_name_prefix}-controller-%j.err",
        "--export=ALL," + ",".join(f"{key}={value}" for key, value in exported.items()),
        str(controller_path),
    ]
    if dependency_job_ids:
        command.insert(-2, "--dependency=afterok:" + ":".join(dependency_job_ids))
    return command


def attach_wave_controller(
    *,
    wave: WaveSpec,
    receipt_path: Path,
    profile_path: Path,
    controller_script: Path,
    log_root: Path,
    simnibs_module: str,
    python_bin: str,
    wait_for_wave_jobs: bool = True,
    worker_script: Path | None = None,
    controller_receipt_key: str | None = None,
    command_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    contract: ControllerContract = DEFAULT_CONTROLLER_CONTRACT,
) -> dict[str, str]:
    if not wave.attach_controller:
        raise ValueError(f"Wave does not use a continuation controller: {wave.key}")
    rows = read_submission_receipt(receipt_path)
    key = controller_receipt_key or _controller_receipt_key(wave)
    if key in rows:
        raise ValueError(f"Controller is already recorded: {key}")
    missing = [job.receipt_key for job in wave.jobs if job.receipt_key not in rows]
    if missing:
        raise ValueError(f"Cannot attach controller; wave stages are missing: {missing}")
    dependencies = (
        tuple(rows[job.receipt_key].job_id for job in wave.jobs)
        if wait_for_wave_jobs
        else ()
    )
    log_root.mkdir(parents=True, exist_ok=True)
    command = build_controller_command(
        wave=wave,
        receipt_path=receipt_path,
        profile_path=profile_path,
        controller_script=controller_script,
        log_root=log_root,
        simnibs_module=simnibs_module,
        python_bin=python_bin,
        dependency_job_ids=dependencies,
        worker_script=worker_script,
        contract=contract,
    )
    try:
        result = command_runner(command, check=True, capture_output=True, text=True)
        job_id = _parse_job_id(result)
        append_receipt_row(
            receipt_path,
            stage=key,
            job_id=job_id,
            dependency=(
                "afterok:" + ":".join(dependencies) if dependencies else ""
            ),
        )
    except Exception as error:
        _write_failure(
            receipt_path=receipt_path,
            wave=wave,
            error=error,
            accepted={job.receipt_key: rows[job.receipt_key].job_id for job in wave.jobs},
        )
        raise
    return {"controller_job_id": job_id, "completed_wave": wave.key}


def attach_missing_controller(
    *,
    receipt_path: Path,
    profile_path: Path,
    controller_script: Path,
    log_root: Path,
    simnibs_module: str,
    python_bin: str,
    worker_script: Path | None = None,
    command_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    wave_plan: tuple[WaveSpec, ...] | None = None,
    contract: ControllerContract = DEFAULT_CONTROLLER_CONTRACT,
) -> dict[str, str]:
    rows = read_submission_receipt(receipt_path)
    candidates = []
    for wave in wave_plan or build_production_wave_plan():
        if not wave.attach_controller:
            continue
        if all(job.receipt_key in rows for job in wave.jobs) and _controller_receipt_key(
            wave
        ) not in rows:
            candidates.append(wave)
    if len(candidates) != 1:
        raise ValueError(
            "Expected exactly one fully submitted wave without a controller; "
            f"found {[wave.key for wave in candidates]}"
        )
    return attach_wave_controller(
        wave=candidates[0],
        receipt_path=receipt_path,
        profile_path=profile_path,
        controller_script=controller_script,
        log_root=log_root,
        simnibs_module=simnibs_module,
        python_bin=python_bin,
        wait_for_wave_jobs=False,
        worker_script=worker_script,
        command_runner=command_runner,
        contract=contract,
    )


def retry_failed_controller(
    *,
    receipt_path: Path,
    profile_path: Path,
    controller_script: Path,
    log_root: Path,
    simnibs_module: str,
    python_bin: str,
    completed_wave_key: str,
    failed_controller_job_id: str,
    worker_script: Path | None = None,
    command_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    wave_plan: tuple[WaveSpec, ...] | None = None,
    contract: ControllerContract = DEFAULT_CONTROLLER_CONTRACT,
) -> dict[str, str]:
    """Append a distinct immediate retry for one explicitly identified controller."""

    waves = {wave.key: wave for wave in (wave_plan or build_production_wave_plan())}
    if completed_wave_key not in waves:
        raise ValueError(f"Unknown completed wave: {completed_wave_key}")
    wave = waves[completed_wave_key]
    base_key = _controller_receipt_key(wave)
    rows = read_submission_receipt(receipt_path)
    attempts: list[tuple[int, str, ReceiptRow]] = []
    if base_key in rows:
        attempts.append((0, base_key, rows[base_key]))
    retry_pattern = re.compile(
        rf"^controller_retry_([0-9]{{3}})_after_{re.escape(wave.key)}$"
    )
    for key, row in rows.items():
        match = retry_pattern.fullmatch(key)
        if match is not None:
            attempts.append((int(match.group(1)), key, row))
    if not attempts:
        raise ValueError(f"No recorded controller exists for wave {wave.key}")
    latest_attempt, _, latest_row = max(attempts)
    if latest_row.job_id != failed_controller_job_id:
        raise ValueError(
            "Failed controller job ID does not match the latest recorded "
            f"controller for {wave.key}: {failed_controller_job_id!r} != "
            f"{latest_row.job_id!r}"
        )
    retry_key = f"controller_retry_{latest_attempt + 1:03d}_after_{wave.key}"
    result = attach_wave_controller(
        wave=wave,
        receipt_path=receipt_path,
        profile_path=profile_path,
        controller_script=controller_script,
        log_root=log_root,
        simnibs_module=simnibs_module,
        python_bin=python_bin,
        wait_for_wave_jobs=False,
        worker_script=worker_script,
        controller_receipt_key=retry_key,
        command_runner=command_runner,
        contract=contract,
    )
    return {
        **result,
        "retry_stage": retry_key,
        "failed_controller_job_id": failed_controller_job_id,
    }


def resume_campaign_submission(
    *,
    receipt_path: Path,
    attach_controller: Callable[[WaveSpec], object],
    release_wave: Callable[[WaveSpec], object],
    wave_plan: tuple[WaveSpec, ...] | None = None,
) -> dict[str, object]:
    """Resume the first incomplete wave without duplicating recorded stages."""

    rows = read_submission_receipt(receipt_path)
    waves = wave_plan or build_production_wave_plan()
    allowed = {key for wave in waves for key in _wave_receipt_keys(wave)}
    retry_patterns = tuple(
        re.compile(rf"^controller_retry_[0-9]{{3}}_after_{re.escape(wave.key)}$")
        for wave in waves
        if wave.attach_controller
    )
    unknown = sorted(
        key
        for key in set(rows) - allowed
        if not any(pattern.fullmatch(key) for pattern in retry_patterns)
    )
    if unknown:
        raise ValueError(f"Submission receipt has unknown stage keys: {unknown}")

    for index, wave in enumerate(waves):
        present = [job.receipt_key in rows for job in wave.jobs]
        later_keys = {
            key for later in waves[index + 1 :] for key in _wave_receipt_keys(later)
        }
        if not all(present) and set(rows) & later_keys:
            raise ValueError(
                f"Submission receipt skips incomplete wave {wave.key}"
            )
        if any(present) and not all(present):
            release = release_wave(wave)
            return {
                "status": "resumed_partial_wave",
                "wave": wave.key,
                "release": release,
            }
        if not any(present):
            if index > 0:
                previous = waves[index - 1]
                previous_controller = _controller_receipt_key(previous)
                if previous.attach_controller and previous_controller in rows:
                    raise ValueError(
                        "No submission is missing: the recorded controller "
                        f"{previous_controller} owns release of {wave.key}"
                    )
            release = release_wave(wave)
            return {
                "status": "resumed_empty_wave",
                "wave": wave.key,
                "release": release,
            }
        if wave.attach_controller:
            controller_key = _controller_receipt_key(wave)
            if controller_key not in rows:
                attached = attach_controller(wave)
                return {
                    "status": "attached_missing_controller",
                    "wave": wave.key,
                    "controller": attached,
                }
        else:
            return {"status": "already_submitted", "wave": wave.key}
    raise ValueError("Submission receipt does not map to the production wave plan")


def release_wave_with_controller(
    *,
    wave: WaveSpec,
    receipt_path: Path,
    profile_path: Path,
    worker_script: Path,
    controller_script: Path,
    log_root: Path,
    simnibs_module: str,
    python_bin: str,
    command_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    stage_plan: tuple[StageSpec, ...] | None = None,
    sbatch_options: dict[str, object] | None = None,
    contract: ControllerContract = DEFAULT_CONTROLLER_CONTRACT,
) -> dict[str, object]:
    jobs = submit_wave(
        wave=wave,
        receipt_path=receipt_path,
        profile=profile_path,
        worker_script=worker_script,
        log_root=log_root,
        command_runner=command_runner,
        stage_plan=stage_plan,
        sbatch_options=sbatch_options,
    )
    controller = None
    if wave.attach_controller:
        controller = attach_wave_controller(
            wave=wave,
            receipt_path=receipt_path,
            profile_path=profile_path,
            controller_script=controller_script,
            log_root=log_root,
            simnibs_module=simnibs_module,
            python_bin=python_bin,
            worker_script=worker_script,
            command_runner=command_runner,
            contract=contract,
        )
    return {"wave": wave.key, "jobs": jobs, "controller": controller}


def advance_controller(
    *,
    profile: OperationalProfile,
    completed_wave_key: str,
    receipt_path: Path,
    release_wave: Callable[[WaveSpec], object],
    wave_plan: tuple[WaveSpec, ...] | None = None,
    validate_stage: Callable[[object, str], dict[str, object]] | None = None,
) -> dict[str, object]:
    """Validate one completed wave and release exactly its successor."""

    waves = wave_plan or build_production_wave_plan()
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
    validator = validate_stage or validate_stage_outputs
    validations = [validator(profile, job.receipt_key) for job in completed.jobs]
    if index + 1 == len(waves):
        return {
            "status": "complete",
            "validated_wave": completed.key,
            "released_wave": None,
            "validations": validations,
        }
    following = waves[index + 1]
    duplicate = [job.receipt_key for job in following.jobs if job.receipt_key in rows]
    if len(duplicate) == len(following.jobs):
        raise ValueError(f"Next wave is already released: {duplicate}")
    release = release_wave(following)
    return {
        "status": "released",
        "validated_wave": completed.key,
        "released_wave": following.key,
        "validations": validations,
        "release": release,
    }
