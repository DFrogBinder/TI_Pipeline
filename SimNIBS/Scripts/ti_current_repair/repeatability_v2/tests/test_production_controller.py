from __future__ import annotations

from pathlib import Path

from ti_current_repair.repeatability_v2.hpc import build_sbatch_command
from ti_current_repair.repeatability_v2.orchestration import (
    build_production_stage_plan,
)
from ti_current_repair.repeatability_v2.production_controller import (
    build_production_wave_plan,
)


def test_wave_plan_preserves_scope_and_qos_headroom() -> None:
    waves = build_production_wave_plan()

    assert [wave.key for wave in waves] == [
        "initial_remesh",
        "remesh_extraction",
        "fixed_simulation",
        "fixed_extraction",
        "derived_qc_0000_0799",
        "derived_qc_0800_1599",
        "final_validation",
    ]
    assert [job.receipt_key for job in waves[0].jobs] == [
        "subject_scaffolds",
        "left_remesh",
        "right_remesh",
    ]
    assert all(wave.array_elements <= 800 for wave in waves)
    assert all(wave.submitted_job_slots <= 999 for wave in waves)

    scientific_tasks = sum(
        job.array_end - job.array_start + 1
        for wave in waves
        for job in wave.jobs
        if job.worker_stage
        in {
            "left_hippocampus_remesh",
            "right_m1_remesh",
            "left_hippocampus_fixed",
            "right_m1_fixed",
        }
    )
    assert scientific_tasks == 1600


def test_qc_waves_cover_original_worker_indices_exactly_once() -> None:
    waves = build_production_wave_plan()
    qc_jobs = [
        job
        for wave in waves
        for job in wave.jobs
        if job.worker_stage == "derived_nifti_qc"
    ]

    assert [
        (job.array_start, job.array_end, job.concurrency) for job in qc_jobs
    ] == [(0, 799, 50), (800, 1599, 50)]
    covered = [
        index
        for job in qc_jobs
        for index in range(job.array_start, job.array_end + 1)
    ]
    assert covered == list(range(1600))


def test_ranged_sbatch_command_keeps_global_qc_indices(tmp_path: Path) -> None:
    qc_stage = next(
        stage
        for stage in build_production_stage_plan()
        if stage.name == "derived_nifti_qc"
    )

    command = build_sbatch_command(
        stage=qc_stage,
        worker_script=tmp_path / "worker.slurm",
        dependency_job_ids=("123",),
        profile=tmp_path / "profile.json",
        array_start=800,
        array_end=1599,
    )

    assert "--array=800-1599%50" in command
    assert "--dependency=afterok:123" in command
    assert any(
        value.startswith("--export=ALL,V2_STAGE=derived_nifti_qc")
        for value in command
    )
