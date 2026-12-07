from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import threading

import pytest

from ti_current_repair.repeatability_v2.hpc import build_sbatch_command
from ti_current_repair.repeatability_v2.orchestration import (
    build_production_stage_plan,
)
from ti_current_repair.repeatability_v2.production_controller import (
    advance_controller,
    append_receipt_row,
    attach_missing_controller,
    attach_wave_controller,
    build_controller_command,
    build_production_wave_plan,
    initialize_submission_receipt,
    read_submission_receipt,
    release_wave_with_controller,
    retry_failed_controller,
    resume_campaign_submission,
    submit_wave,
)
from ti_current_repair.repeatability_v2 import production_controller
from ti_current_repair.repeatability_v2.profile import OperationalProfile
from ti_current_repair.repeatability_v2.tests.test_campaign_validation import (
    _profile,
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


def test_ranged_sbatch_command_maps_global_qc_indices_through_offset(
    tmp_path: Path,
) -> None:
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
        log_root=tmp_path / "logs",
    )

    assert "--array=0-799%50" in command
    assert "--array=800-1599%50" not in command
    assert "--dependency=afterok:123" in command
    assert f"--output={tmp_path / 'logs'}/%x-%A_%a.out" in command
    assert f"--error={tmp_path / 'logs'}/%x-%A_%a.err" in command
    assert any(
        value.endswith("V2_TASK_OFFSET=800")
        for value in command
    )


def test_existing_three_row_receipt_is_read_without_rewriting(tmp_path: Path) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "subject_scaffolds\t100\t\n"
        "left_remesh\t101\tafterok:100\n"
        "right_remesh\t102\tafterok:100\n",
        encoding="utf-8",
    )
    before = receipt.read_bytes()

    rows = read_submission_receipt(receipt)

    assert list(rows) == ["subject_scaffolds", "left_remesh", "right_remesh"]
    assert rows["right_remesh"].job_id == "102"
    assert receipt.read_bytes() == before


def test_receipt_rejects_duplicate_or_malformed_rows(tmp_path: Path) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "left_remesh\t101\t\n"
        "left_remesh\t102\t\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        read_submission_receipt(receipt)

    receipt.write_text(
        "stage\tjob_id\tdependency\nleft_remesh\tnot-a-job\t\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="job ID"):
        read_submission_receipt(receipt)


def test_append_receipt_row_refuses_duplicate_stage(tmp_path: Path) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    initialize_submission_receipt(receipt)
    append_receipt_row(
        receipt,
        stage="subject_scaffolds",
        job_id="100",
        dependency="",
    )

    with pytest.raises(ValueError, match="already recorded"):
        append_receipt_row(
            receipt,
            stage="subject_scaffolds",
            job_id="101",
            dependency="",
        )


def test_receipt_initialization_is_atomic_across_concurrent_callers(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    barrier = threading.Barrier(2)

    def initialize() -> str:
        barrier.wait(timeout=2)
        try:
            initialize_submission_receipt(receipt)
        except ValueError:
            return "rejected"
        return "created"

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = sorted(executor.map(lambda _: initialize(), range(2)))

    assert outcomes == ["created", "rejected"]
    assert receipt.read_text(encoding="utf-8") == "stage\tjob_id\tdependency\n"


def test_initial_recovery_validation_binds_profile_and_previous_receipt(
    tmp_path: Path,
) -> None:
    profile_path = tmp_path / "campaign" / "operational_profile.json"
    profile_path.parent.mkdir()
    payload = _profile(tmp_path)
    Path(str(payload["output_root"])).mkdir()
    Path(str(payload["cache_root"])).mkdir()
    subject = payload["study_config"]["subjects"][0]
    target = payload["study_config"]["targets"][0]
    (Path(str(payload["cache_root"])) / "_subject_scaffolds" / subject / "attempts").mkdir(
        parents=True
    )
    (Path(str(payload["output_root"])) / subject / target / "remesh").mkdir(
        parents=True
    )
    profile_path.write_text(__import__("json").dumps(payload), encoding="utf-8")
    receipt = profile_path.parent / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "subject_scaffolds\t100\t\n"
        "left_remesh\t101\tafterok:100\n"
        "right_remesh\t102\tafterok:100\n",
        encoding="utf-8",
    )

    result = production_controller.validate_initial_recovery(
        profile_path=profile_path,
        previous_receipt_path=receipt,
    )

    assert result == {
        "status": "ready",
        "profile": str(profile_path.resolve()),
        "previous_receipt": str(receipt.resolve()),
        "initial_wave_receipt_stages": [
            "subject_scaffolds",
            "left_remesh",
            "right_remesh",
        ],
        "output_root": str(Path(str(payload["output_root"])).resolve()),
        "cache_root": str(Path(str(payload["cache_root"])).resolve()),
    }


def test_initial_recovery_validation_rejects_unrelated_regular_file(
    tmp_path: Path,
) -> None:
    profile_path = tmp_path / "operational_profile.json"
    payload = _profile(tmp_path)
    Path(str(payload["output_root"])).mkdir()
    Path(str(payload["cache_root"])).mkdir()
    profile_path.write_text(__import__("json").dumps(payload), encoding="utf-8")
    unrelated = tmp_path / "README.md"
    unrelated.write_text("not a receipt\n", encoding="utf-8")

    with pytest.raises(ValueError, match="receipt header"):
        production_controller.validate_initial_recovery(
            profile_path=profile_path,
            previous_receipt_path=unrelated,
        )


def test_submit_wave_persists_accepted_jobs_before_later_failure(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    initialize_submission_receipt(receipt)
    wave = build_production_wave_plan()[2]
    commands: list[list[str]] = []

    def runner(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if len(commands) == 1:
            return subprocess.CompletedProcess(command, 0, stdout="200;cluster\n")
        raise subprocess.CalledProcessError(1, command, stderr="QOS rejected")

    with pytest.raises(subprocess.CalledProcessError):
        submit_wave(
            wave=wave,
            receipt_path=receipt,
            profile=tmp_path / "profile.json",
            worker_script=tmp_path / "worker.slurm",
            command_runner=runner,
        )

    rows = read_submission_receipt(receipt)
    assert list(rows) == ["cache"]
    failures = list(tmp_path.glob("submitted_job_ids.fixed_simulation.failure-*.json"))
    assert len(failures) == 1
    assert "QOS rejected" in failures[0].read_text(encoding="utf-8")


def test_submit_wave_rejects_invalid_job_id_and_records_failure(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    initialize_submission_receipt(receipt)

    def runner(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 0, stdout="not-a-job\n")

    with pytest.raises(RuntimeError, match="invalid job ID"):
        submit_wave(
            wave=build_production_wave_plan()[1],
            receipt_path=receipt,
            profile=tmp_path / "profile.json",
            worker_script=tmp_path / "worker.slurm",
            command_runner=runner,
        )

    assert read_submission_receipt(receipt) == {}
    assert len(list(tmp_path.glob("*.failure-*.json"))) == 1


def test_advance_controller_validates_active_first_wave_before_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = OperationalProfile.from_mapping(_profile(tmp_path))
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "subject_scaffolds\t100\t\n"
        "left_remesh\t101\tafterok:100\n"
        "right_remesh\t102\tafterok:100\n",
        encoding="utf-8",
    )
    validated: list[str] = []
    released: list[str] = []
    monkeypatch.setattr(
        "ti_current_repair.repeatability_v2.production_controller.validate_stage_outputs",
        lambda _profile, stage: validated.append(stage)
        or {"status": "complete", "stage": stage},
    )

    result = advance_controller(
        profile=profile,
        completed_wave_key="initial_remesh",
        receipt_path=receipt,
        release_wave=lambda wave: released.append(wave.key) or {"job": "200"},
    )

    assert validated == ["subject_scaffolds", "left_remesh", "right_remesh"]
    assert released == ["remesh_extraction"]
    assert result["released_wave"] == "remesh_extraction"


def test_advance_controller_refuses_already_released_next_wave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = OperationalProfile.from_mapping(_profile(tmp_path))
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "subject_scaffolds\t100\t\n"
        "left_remesh\t101\tafterok:100\n"
        "right_remesh\t102\tafterok:100\n"
        "remesh_extract\t200\t\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "ti_current_repair.repeatability_v2.production_controller.validate_stage_outputs",
        lambda _profile, stage: {"status": "complete", "stage": stage},
    )

    with pytest.raises(ValueError, match="already released"):
        advance_controller(
            profile=profile,
            completed_wave_key="initial_remesh",
            receipt_path=receipt,
            release_wave=lambda wave: pytest.fail(f"released {wave.key}"),
        )


def test_submit_wave_resumes_missing_jobs_without_resubmitting_cache(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    initialize_submission_receipt(receipt)
    append_receipt_row(receipt, stage="cache", job_id="200", dependency="")
    submitted: list[list[str]] = []

    def runner(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        submitted.append(command)
        return subprocess.CompletedProcess(
            command, 0, stdout=f"{200 + len(submitted)}\n"
        )

    result = submit_wave(
        wave=build_production_wave_plan()[2],
        receipt_path=receipt,
        profile=tmp_path / "profile.json",
        worker_script=tmp_path / "worker.slurm",
        command_runner=runner,
    )

    assert result == {"cache": "200", "left_fixed": "201", "right_fixed": "202"}
    assert len(submitted) == 2
    assert all("--dependency=afterok:200" in command for command in submitted)


def test_attach_missing_controller_omits_stale_completed_job_dependencies(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "subject_scaffolds\t100\t\n"
        "left_remesh\t101\tafterok:100\n"
        "right_remesh\t102\tafterok:100\n",
        encoding="utf-8",
    )
    commands: list[list[str]] = []

    def runner(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="103;cluster\n")

    result = attach_missing_controller(
        receipt_path=receipt,
        profile_path=tmp_path / "profile.json",
        controller_script=tmp_path / "controller.slurm",
        log_root=tmp_path / "logs",
        simnibs_module="SimNIBS/4.6.0-foss-2025b",
        python_bin="python",
        command_runner=runner,
    )

    assert result == {
        "controller_job_id": "103",
        "completed_wave": "initial_remesh",
    }
    assert len(commands) == 1
    command = commands[0]
    assert not any(value.startswith("--dependency=") for value in command)
    export = next(value for value in command if value.startswith("--export="))
    assert "V2_COMPLETED_WAVE=initial_remesh" in export
    assert f"V2_SUBMISSION_RECEIPT={receipt}" in export
    assert "SIMNIBS_MODULE=SimNIBS/4.6.0-foss-2025b" in export
    controller = read_submission_receipt(receipt)[
        "controller_after_initial_remesh"
    ]
    assert controller.job_id == "103"
    assert controller.dependency == ""


def test_attach_wave_controller_keeps_dependency_for_new_active_wave(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "subject_scaffolds\t100\t\n"
        "left_remesh\t101\tafterok:100\n"
        "right_remesh\t102\tafterok:100\n",
        encoding="utf-8",
    )
    commands: list[list[str]] = []

    def runner(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="103\n")

    attach_wave_controller(
        wave=build_production_wave_plan()[0],
        receipt_path=receipt,
        profile_path=tmp_path / "profile.json",
        controller_script=tmp_path / "controller.slurm",
        log_root=tmp_path / "logs",
        simnibs_module="SimNIBS/4.6.0-foss-2025b",
        python_bin="python",
        command_runner=runner,
    )

    assert "--dependency=afterok:100:101:102" in commands[0]
    controller = read_submission_receipt(receipt)[
        "controller_after_initial_remesh"
    ]
    assert controller.dependency == "afterok:100:101:102"


def test_controller_command_exports_absolute_repo_and_script_paths(
    tmp_path: Path,
) -> None:
    command = build_controller_command(
        wave=build_production_wave_plan()[0],
        receipt_path=tmp_path / "receipt.tsv",
        profile_path=tmp_path / "profile.json",
        controller_script=tmp_path / "hpc" / "controller.slurm",
        log_root=tmp_path / "logs",
        simnibs_module="SimNIBS/4.6.0-foss-2025b",
        python_bin="python",
        dependency_job_ids=(),
    )

    export = next(value for value in command if value.startswith("--export="))
    assert "V2_PIPELINE_DIR=" in export
    assert f"V2_WORKER_SCRIPT={tmp_path / 'hpc' / 'worker.slurm'}" in export
    assert f"V2_CONTROLLER_SCRIPT={tmp_path / 'hpc' / 'controller.slurm'}" in export


def test_retry_failed_controller_appends_distinct_attempt_without_dependency(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "subject_scaffolds\t100\t\n"
        "left_remesh\t101\tafterok:100\n"
        "right_remesh\t102\tafterok:100\n"
        "controller_after_initial_remesh\t103\t\n",
        encoding="utf-8",
    )
    commands: list[list[str]] = []

    def runner(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="104\n")

    result = retry_failed_controller(
        receipt_path=receipt,
        profile_path=tmp_path / "profile.json",
        controller_script=tmp_path / "hpc" / "controller.slurm",
        log_root=tmp_path / "logs",
        simnibs_module="SimNIBS/4.6.0-foss-2025b",
        python_bin="python",
        completed_wave_key="initial_remesh",
        failed_controller_job_id="103",
        command_runner=runner,
    )

    assert result["controller_job_id"] == "104"
    assert result["retry_stage"] == "controller_retry_001_after_initial_remesh"
    assert not any(value.startswith("--dependency=") for value in commands[0])
    rows = read_submission_receipt(receipt)
    assert rows["controller_after_initial_remesh"].job_id == "103"
    assert rows["controller_retry_001_after_initial_remesh"].job_id == "104"


def test_attach_wave_controller_refuses_duplicate_controller(tmp_path: Path) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "subject_scaffolds\t100\t\n"
        "left_remesh\t101\tafterok:100\n"
        "right_remesh\t102\tafterok:100\n"
        "controller_after_initial_remesh\t103\tafterok:100:101:102\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="already recorded"):
        attach_wave_controller(
            wave=build_production_wave_plan()[0],
            receipt_path=receipt,
            profile_path=tmp_path / "profile.json",
            controller_script=tmp_path / "controller.slurm",
            log_root=tmp_path / "logs",
            simnibs_module="SimNIBS/4.6.0-foss-2025b",
            python_bin="python",
            command_runner=lambda *_args, **_kwargs: pytest.fail("submitted"),
        )


def test_attach_wave_controller_records_submission_failure(tmp_path: Path) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "subject_scaffolds\t100\t\n"
        "left_remesh\t101\tafterok:100\n"
        "right_remesh\t102\tafterok:100\n",
        encoding="utf-8",
    )

    def runner(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.CalledProcessError(1, command, stderr="controller QOS failure")

    with pytest.raises(subprocess.CalledProcessError):
        attach_wave_controller(
            wave=build_production_wave_plan()[0],
            receipt_path=receipt,
            profile_path=tmp_path / "profile.json",
            controller_script=tmp_path / "controller.slurm",
            log_root=tmp_path / "logs",
            simnibs_module="SimNIBS/4.6.0-foss-2025b",
            python_bin="python",
            command_runner=runner,
        )

    failures = list(tmp_path.glob("submitted_job_ids.initial_remesh.failure-*.json"))
    assert len(failures) == 1
    assert "controller QOS failure" in failures[0].read_text(encoding="utf-8")


def test_full_controller_chain_dry_run_releases_every_stage_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = OperationalProfile.from_mapping(_profile(tmp_path))
    profile_path = tmp_path / "profile.json"
    receipt = tmp_path / "submitted_job_ids.tsv"
    initialize_submission_receipt(receipt)
    commands: list[list[str]] = []

    def runner(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(
            command, 0, stdout=f"{1000 + len(commands)}\n"
        )

    monkeypatch.setattr(
        "ti_current_repair.repeatability_v2.production_controller.validate_stage_outputs",
        lambda _profile, stage: {"status": "complete", "stage": stage},
    )
    waves = build_production_wave_plan()

    release_wave_with_controller(
        wave=waves[0],
        receipt_path=receipt,
        profile_path=profile_path,
        worker_script=tmp_path / "worker.slurm",
        controller_script=tmp_path / "controller.slurm",
        log_root=tmp_path / "logs",
        simnibs_module="SimNIBS/4.6.0-foss-2025b",
        python_bin="python",
        command_runner=runner,
    )
    for completed in waves[:-1]:
        advance_controller(
            profile=profile,
            completed_wave_key=completed.key,
            receipt_path=receipt,
            release_wave=lambda wave: release_wave_with_controller(
                wave=wave,
                receipt_path=receipt,
                profile_path=profile_path,
                worker_script=tmp_path / "worker.slurm",
                controller_script=tmp_path / "controller.slurm",
                log_root=tmp_path / "logs",
                simnibs_module="SimNIBS/4.6.0-foss-2025b",
                python_bin="python",
                command_runner=runner,
            ),
        )

    rows = read_submission_receipt(receipt)
    expected_worker_keys = {
        job.receipt_key for wave in waves for job in wave.jobs
    }
    expected_controller_keys = {
        f"controller_after_{wave.key}" for wave in waves if wave.attach_controller
    }
    assert set(rows) == expected_worker_keys | expected_controller_keys
    assert len(commands) == len(expected_worker_keys) + len(expected_controller_keys)
    worker_arrays = [
        value
        for command in commands
        for value in command
        if value.startswith("--array=")
    ]
    assert "--array=0-799%50" in worker_arrays
    assert "--array=800-1599%50" not in worker_arrays
    assert worker_arrays.count("--array=0-799%50") == 4
    assert any(
        value.endswith("V2_TASK_OFFSET=800")
        for command in commands
        for value in command
        if value.startswith("--export=")
    )
    assert "final_validation" in rows


def test_resume_campaign_continues_partially_submitted_wave(tmp_path: Path) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "subject_scaffolds\t100\t\n"
        "left_remesh\t101\tafterok:100\n"
        "right_remesh\t102\tafterok:100\n"
        "controller_after_initial_remesh\t103\tafterok:100:101:102\n"
        "remesh_extract\t200\t\n"
        "controller_after_remesh_extraction\t201\tafterok:200\n"
        "cache\t300\t\n",
        encoding="utf-8",
    )
    released: list[str] = []

    result = resume_campaign_submission(
        receipt_path=receipt,
        attach_controller=lambda wave: pytest.fail(f"attached {wave.key}"),
        release_wave=lambda wave: released.append(wave.key) or {"resumed": wave.key},
    )

    assert released == ["fixed_simulation"]
    assert result == {
        "status": "resumed_partial_wave",
        "wave": "fixed_simulation",
        "release": {"resumed": "fixed_simulation"},
    }


def test_resume_campaign_attaches_controller_to_completed_initial_wave(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "subject_scaffolds\t100\t\n"
        "left_remesh\t101\tafterok:100\n"
        "right_remesh\t102\tafterok:100\n",
        encoding="utf-8",
    )
    attached: list[str] = []

    result = resume_campaign_submission(
        receipt_path=receipt,
        attach_controller=lambda wave: attached.append(wave.key)
        or {"attached": wave.key},
        release_wave=lambda wave: pytest.fail(f"released {wave.key}"),
    )

    assert attached == ["initial_remesh"]
    assert result == {
        "status": "attached_missing_controller",
        "wave": "initial_remesh",
        "controller": {"attached": "initial_remesh"},
    }
