from __future__ import annotations

from pathlib import Path
import os
import subprocess

from ti_current_repair.repeatability_v2.cli import build_parser
from ti_current_repair.repeatability_v2.hpc import (
    build_sbatch_command,
    task_for_stage,
)
from ti_current_repair.repeatability_v2.orchestration import (
    build_production_stage_plan,
)
from ti_current_repair.repeatability_v2.worker import simulation_manifest_path


def test_task_mapping_covers_exact_full_scope() -> None:
    left_first = task_for_stage("left_hippocampus_remesh", 0)
    left_last = task_for_stage("left_hippocampus_remesh", 399)
    right_fixed = task_for_stage("right_m1_fixed", 40)
    cache_last = task_for_stage("fixed_cache_preparation", 19)
    scaffold_last = task_for_stage("subject_scaffold_preparation", 9)

    assert left_first == {
        "subject_index": 0,
        "target": "left_hippocampus",
        "condition": "remesh",
        "repeat": 1,
    }
    assert left_last == {
        "subject_index": 9,
        "target": "left_hippocampus",
        "condition": "remesh",
        "repeat": 40,
    }
    assert right_fixed == {
        "subject_index": 1,
        "target": "right_m1",
        "condition": "fixed_mesh",
        "repeat": 1,
    }
    assert cache_last == {"subject_index": 9, "target": "right_m1"}
    assert scaffold_last == {"subject_index": 9}


def test_sbatch_command_encodes_array_resources_and_afterok_dependencies(
    tmp_path: Path,
) -> None:
    stage = build_production_stage_plan()[5]
    command = build_sbatch_command(
        stage=stage,
        worker_script=tmp_path / "worker.slurm",
        dependency_job_ids=("123", "456"),
        profile=tmp_path / "profile.json",
    )

    assert command[:2] == ["sbatch", "--parsable"]
    assert "--array=0-399%50" in command
    assert "--cpus-per-task=8" in command
    assert "--mem=32G" in command
    assert "--time=08:00:00" in command
    assert "--dependency=afterok:123:456" in command
    assert any(
        value.startswith("--export=ALL,V2_STAGE=left_hippocampus_fixed")
        for value in command
    )


def test_hpc_shell_scripts_parse_and_do_not_name_simnibs401() -> None:
    package = Path(__file__).resolve().parents[1]
    submit = package / "hpc" / "submit.sh"
    worker = package / "hpc" / "worker.slurm"
    controller = package / "hpc" / "controller.slurm"

    assert subprocess.run(["bash", "-n", str(submit)], check=False).returncode == 0
    assert subprocess.run(["bash", "-n", str(worker)], check=False).returncode == 0
    assert controller.is_file()
    assert os.access(submit, os.X_OK)
    assert os.access(controller, os.X_OK)
    assert subprocess.run(["bash", "-n", str(controller)], check=False).returncode == 0
    assert "4.0.1" not in submit.read_text(encoding="utf-8")
    assert "4.0.1" not in worker.read_text(encoding="utf-8")
    assert "4.0.1" not in controller.read_text(encoding="utf-8")
    assert "SIMNIBS_MODULE" in submit.read_text(encoding="utf-8")
    assert "EXPECTED_SIMNIBS_VERSION" in submit.read_text(encoding="utf-8")
    assert 'mkdir -p "${V2_LOG_ROOT}"' in submit.read_text(encoding="utf-8")
    submit_text = submit.read_text(encoding="utf-8")
    assert "V2_LOCAL_VALIDATION" not in submit_text
    assert "V2_HPC_PILOT" not in submit_text
    assert "release-gate" not in submit_text
    assert "V2_RUN_CONFIRMATION" in submit_text
    assert "submit-full-1600" in submit_text
    assert "initial-submit" in submit_text
    assert "attach-controller" in submit_text
    assert "submit_stage" not in submit_text
    assert "resume" in submit_text
    assert "LOADEDMODULES" in submit_text
    assert "simnibs.__version__" in submit_text
    assert "V2_SUBMISSION_RECEIPT" in submit_text
    assert "Set V2_SUBMISSION_RECEIPT explicitly" in submit_text
    worker_text = worker.read_text(encoding="utf-8")
    assert "export PYTHONNOUSERSITE=1" in worker_text
    assert 'if ! module load "${SIMNIBS_MODULE}"' in worker_text
    assert "simnibs.__version__" in worker_text
    controller_text = controller.read_text(encoding="utf-8")
    assert "advance-controller" in controller_text
    assert "SimNIBS/4.6.0-foss-2025b" in controller_text
    assert "V2_SUBMISSION_RECEIPT" in controller_text
    assert "V2_COMPLETED_WAVE" in controller_text
    assert "V2_PIPELINE_DIR" in controller_text
    assert "V2_WORKER_SCRIPT" in controller_text
    assert "V2_CONTROLLER_SCRIPT" in controller_text
    assert "BASH_SOURCE" not in controller_text


def test_worker_manifest_path_matches_condition_and_repeat_layout(
    tmp_path: Path,
) -> None:
    path = simulation_manifest_path(
        output_root=tmp_path,
        subject="sub-CC110174",
        target="right_m1",
        condition="fixed_mesh",
        repeat=40,
    )
    assert path == (
        tmp_path
        / "sub-CC110174"
        / "right_m1"
        / "fixed_mesh"
        / "repeat_040"
        / "task_manifest.json"
    )


def test_controller_cli_exposes_initial_attach_retry_and_internal_advance() -> None:
    parser = build_parser()
    common = [
        "--profile",
        "/campaign/profile.json",
        "--receipt",
        "/campaign/submitted_job_ids.tsv",
        "--log-root",
        "/campaign/logs",
        "--simnibs-module",
        "SimNIBS/4.6.0-foss-2025b",
    ]

    assert parser.parse_args(["initial-submit", *common]).command == "initial-submit"
    assert (
        parser.parse_args(["attach-controller", *common]).command
        == "attach-controller"
    )
    advanced = parser.parse_args(
        ["advance-controller", *common, "--completed-wave", "initial_remesh"]
    )
    assert advanced.command == "advance-controller"
    assert advanced.completed_wave == "initial_remesh"
    retry = parser.parse_args(
        [
            "retry-controller",
            *common,
            "--completed-wave",
            "initial_remesh",
            "--failed-controller-job-id",
            "103",
        ]
    )
    assert retry.command == "retry-controller"
    assert retry.failed_controller_job_id == "103"
