"""Slurm array mapping and command construction for the v2 stage graph."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Mapping

from .config import CANONICAL_SUBJECTS
from .orchestration import StageSpec


SIMULATION_STAGE = {
    "left_hippocampus_remesh": ("left_hippocampus", "remesh"),
    "right_m1_remesh": ("right_m1", "remesh"),
    "left_hippocampus_fixed": ("left_hippocampus", "fixed_mesh"),
    "right_m1_fixed": ("right_m1", "fixed_mesh"),
}


def _simulation_task(target: str, condition: str, index: int) -> dict[str, object]:
    if index < 0 or index >= len(CANONICAL_SUBJECTS) * 40:
        raise IndexError(f"Simulation task index outside 0..399: {index}")
    return {
        "subject_index": index // 40,
        "target": target,
        "condition": condition,
        "repeat": index % 40 + 1,
    }


def task_for_stage(stage: str, index: int) -> dict[str, object]:
    if stage == "subject_scaffold_preparation":
        if index < 0 or index >= len(CANONICAL_SUBJECTS):
            raise IndexError(f"Scaffold task index outside 0..9: {index}")
        return {"subject_index": index}
    if stage in SIMULATION_STAGE:
        target, condition = SIMULATION_STAGE[stage]
        return _simulation_task(target, condition, index)
    if stage == "fixed_cache_preparation":
        if index < 0 or index >= 20:
            raise IndexError(f"Fixed-cache task index outside 0..19: {index}")
        return {
            "subject_index": index // 2,
            "target": ("left_hippocampus", "right_m1")[index % 2],
        }
    if stage in {
        "remesh_native_extraction_validation",
        "final_native_extraction_geometry_validation",
    }:
        if index < 0 or index >= 800:
            raise IndexError(f"Extraction task index outside 0..799: {index}")
        condition = (
            "remesh" if stage == "remesh_native_extraction_validation" else "fixed_mesh"
        )
        target = "left_hippocampus" if index < 400 else "right_m1"
        return _simulation_task(target, condition, index % 400)
    if stage == "derived_nifti_qc":
        if index < 0 or index >= 1600:
            raise IndexError(f"NIfTI QC task index outside 0..1599: {index}")
        block, local = divmod(index, 400)
        condition, target = (
            ("remesh", "left_hippocampus"),
            ("remesh", "right_m1"),
            ("fixed_mesh", "left_hippocampus"),
            ("fixed_mesh", "right_m1"),
        )[block]
        return _simulation_task(target, condition, local)
    if stage == "final_campaign_validation":
        if index != 0:
            raise IndexError(f"Final-validation task index must be 0: {index}")
        return {}
    raise ValueError(f"Unknown v2 production stage: {stage}")


def build_sbatch_command(
    *,
    stage: StageSpec,
    worker_script: Path,
    dependency_job_ids: tuple[str, ...],
    profile: Path,
    array_start: int = 0,
    array_end: int | None = None,
    log_root: Path | None = None,
    environment_prefix: str = "V2",
    job_name_prefix: str = "repv2",
    extra_exports: Mapping[str, str] | None = None,
    array_indices: tuple[int, ...] | None = None,
) -> list[str]:
    if array_indices is not None:
        if array_start != 0 or array_end is not None:
            raise ValueError(
                "Sparse array indices cannot be combined with an array range"
            )
        if not array_indices:
            raise ValueError("Sparse array indices cannot be empty")
        indices = tuple(sorted(set(array_indices)))
        if indices != array_indices:
            raise ValueError("Sparse array indices must be unique and sorted")
        if indices[0] < 0 or indices[-1] >= stage.task_count:
            raise ValueError(
                f"Sparse array indices are outside stage {stage.name} scope "
                f"0..{stage.task_count - 1}"
            )
    else:
        indices = ()
    if array_end is None:
        array_end = stage.task_count - 1
    if not 0 <= array_start <= array_end < stage.task_count:
        raise ValueError(
            f"Array range {array_start}..{array_end} is outside "
            f"stage {stage.name} scope 0..{stage.task_count - 1}"
        )
    if not profile.is_absolute():
        profile = profile.resolve()
    if re.fullmatch(r"[A-Z][A-Z0-9_]*", environment_prefix) is None:
        raise ValueError("Slurm environment prefix is invalid")
    if re.fullmatch(r"[A-Za-z0-9_-]+", job_name_prefix) is None:
        raise ValueError("Slurm job-name prefix is invalid")
    local_array_end = array_end - array_start
    exported = {
        f"{environment_prefix}_STAGE": stage.name,
        f"{environment_prefix}_PROFILE": str(profile),
    }
    if array_start:
        exported[f"{environment_prefix}_TASK_OFFSET"] = str(array_start)
    for key, value in (extra_exports or {}).items():
        if re.fullmatch(r"[A-Z][A-Z0-9_]*", str(key)) is None:
            raise ValueError(f"Invalid Slurm export name: {key!r}")
        if key in exported:
            raise ValueError(f"Duplicate Slurm export name: {key}")
        exported[str(key)] = str(value)
    if any("," in value for value in exported.values()):
        raise ValueError("Slurm export values cannot contain commas")
    exports = "--export=ALL," + ",".join(
        f"{key}={value}" for key, value in exported.items()
    )
    array_spec = (
        _compact_array_indices(indices)
        if indices
        else f"0-{local_array_end}"
    )
    command = [
        "sbatch",
        "--parsable",
        f"--array={array_spec}%{stage.concurrency}",
        f"--cpus-per-task={stage.cpus}",
        f"--mem={stage.memory_gb}G",
        f"--time={stage.walltime}",
        f"--job-name={job_name_prefix}-{stage.name}",
        exports,
    ]
    if log_root is not None:
        root = log_root.resolve()
        command.extend(
            (
                f"--output={root}/%x-%A_%a.out",
                f"--error={root}/%x-%A_%a.err",
            )
        )
    if dependency_job_ids:
        if any(not value.isdigit() for value in dependency_job_ids):
            raise ValueError("Slurm dependency job IDs must be numeric")
        command.append("--dependency=afterok:" + ":".join(dependency_job_ids))
    command.append(str(worker_script))
    return command


def _compact_array_indices(indices: tuple[int, ...]) -> str:
    """Render sorted task indices as a Slurm array without remapping them."""

    ranges: list[str] = []
    start = previous = indices[0]
    for value in indices[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)
