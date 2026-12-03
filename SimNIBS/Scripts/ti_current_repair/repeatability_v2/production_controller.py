"""QOS-safe operational waves for the full repeatability-v2 campaign."""

from __future__ import annotations

from dataclasses import dataclass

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
