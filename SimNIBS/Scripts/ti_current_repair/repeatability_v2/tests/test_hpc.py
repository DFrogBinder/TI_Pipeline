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


def _fake_worker_runtime(
    tmp_path: Path, *, requeue_exit: int, restart_count: int = 0
) -> tuple[Path, dict[str, str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    module = bin_dir / "module"
    module.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    python = bin_dir / "python"
    python.write_text(
        "#!/bin/sh\n"
        "if [ \"${1:-}\" = \"-c\" ]; then exit 0; fi\n"
        "exit 7\n",
        encoding="utf-8",
    )
    scontrol = bin_dir / "scontrol"
    scontrol.write_text(
        "#!/bin/sh\n"
        "echo \"synthetic requeue response: $*\" >&2\n"
        f"exit {requeue_exit}\n",
        encoding="utf-8",
    )
    for executable in (module, python, scontrol):
        executable.chmod(0o755)
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "V2_STAGE": "subject_scaffold_preparation",
        "V2_PROFILE": str(tmp_path / "profile.json"),
        "SIMNIBS_MODULE": "SimNIBS/4.6.0-foss-2025b",
        "EXPECTED_SIMNIBS_VERSION": "4.6.0",
        "SLURM_ARRAY_TASK_ID": "0",
        "SLURM_ARRAY_JOB_ID": "9000",
        "SLURM_JOB_ID": "9001",
        "SLURM_RESTART_COUNT": str(restart_count),
    }
    return bin_dir, env


def _run_fake_worker(
    tmp_path: Path, *, requeue_exit: int, restart_count: int = 0
) -> subprocess.CompletedProcess[str]:
    _, env = _fake_worker_runtime(
        tmp_path, requeue_exit=requeue_exit, restart_count=restart_count
    )
    worker = Path(__file__).resolve().parents[1] / "hpc" / "worker.slurm"
    return subprocess.run(
        ["bash", str(worker)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def _fake_submit_python(tmp_path: Path) -> tuple[Path, Path]:
    capture = tmp_path / "python-arguments.txt"
    python = tmp_path / "fake-python"
    python.write_text(
        "#!/bin/sh\n"
        "if [ \"${1:-}\" = \"-c\" ]; then exit 0; fi\n"
        f"printf '%s\\n' \"$@\" > '{capture}'\n"
        "exit 0\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    return python, capture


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


def test_ranged_sbatch_command_uses_local_array_with_global_task_offset(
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
    assert any(
        value
        == (
            "--export=ALL,V2_STAGE=derived_nifti_qc,"
            f"V2_PROFILE={tmp_path / 'profile.json'},V2_TASK_OFFSET=800"
        )
        for value in command
    )


def test_worker_adds_valid_task_offset_to_local_slurm_index(tmp_path: Path) -> None:
    bin_dir, env = _fake_worker_runtime(tmp_path, requeue_exit=0)
    capture = tmp_path / "python-arguments.txt"
    python = bin_dir / "python"
    python.write_text(
        "#!/bin/sh\n"
        "if [ \"${1:-}\" = \"-c\" ]; then exit 0; fi\n"
        f"printf '%s\\n' \"$@\" > '{capture}'\n"
        "exit 0\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    env["V2_STAGE"] = "derived_nifti_qc"
    env["V2_TASK_OFFSET"] = "800"
    env["SLURM_ARRAY_TASK_ID"] = "17"
    worker = Path(__file__).resolve().parents[1] / "hpc" / "worker.slurm"

    result = subprocess.run(
        ["bash", str(worker)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    arguments = capture.read_text(encoding="utf-8").splitlines()
    assert arguments[arguments.index("--task-index") + 1] == "817"


def test_worker_rejects_non_numeric_task_offset(tmp_path: Path) -> None:
    _, env = _fake_worker_runtime(tmp_path, requeue_exit=0)
    env["V2_TASK_OFFSET"] = "not-an-integer"
    worker = Path(__file__).resolve().parents[1] / "hpc" / "worker.slurm"

    result = subprocess.run(
        ["bash", str(worker)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert "V2_TASK_OFFSET must be a non-negative integer" in result.stderr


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


def test_worker_requeue_rejection_is_a_terminal_failure(tmp_path: Path) -> None:
    result = _run_fake_worker(tmp_path, requeue_exit=1)

    assert result.returncode != 0
    assert "synthetic requeue response: requeue 9000_0" in result.stderr
    assert "Failed to requeue Slurm task 9000_0" in result.stderr


def test_worker_requeue_acceptance_returns_success(tmp_path: Path) -> None:
    result = _run_fake_worker(tmp_path, requeue_exit=0)

    assert result.returncode == 0
    assert "synthetic requeue response: requeue 9000_0" in result.stderr
    assert "Requeue accepted for Slurm task 9000_0" in result.stderr


def test_worker_second_failure_is_terminal_without_another_requeue(
    tmp_path: Path,
) -> None:
    result = _run_fake_worker(tmp_path, requeue_exit=0, restart_count=1)

    assert result.returncode == 7
    assert "synthetic requeue response" not in result.stderr
    assert "Terminal failure after bounded retry" in result.stderr


def test_recover_initial_wave_delegates_to_existing_initial_submit(
    tmp_path: Path,
) -> None:
    package = Path(__file__).resolve().parents[1]
    submit = package / "hpc" / "submit.sh"
    python, capture = _fake_submit_python(tmp_path)
    previous_receipt = tmp_path / "submitted_job_ids.failed.tsv"
    previous_receipt.write_text("stage\tjob_id\tdependency\n", encoding="utf-8")
    recovery_receipt = tmp_path / "submitted_job_ids.recovery.tsv"
    env = {
        **os.environ,
        "PYTHON_BIN": str(python),
        "LOADEDMODULES": "SimNIBS/4.6.0-foss-2025b",
        "V2_PROFILE": str(tmp_path / "operational_profile.json"),
        "V2_LOG_ROOT": str(tmp_path / "logs"),
        "V2_SUBMISSION_RECEIPT": str(recovery_receipt),
        "V2_PREVIOUS_SUBMISSION_RECEIPT": str(previous_receipt),
        "V2_RECOVERY_CONFIRMATION": "recover-full-initial-wave-810",
        "SIMNIBS_MODULE": "SimNIBS/4.6.0-foss-2025b",
        "EXPECTED_SIMNIBS_VERSION": "4.6.0",
    }

    result = subprocess.run(
        ["bash", str(submit), "recover-initial-wave"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    arguments = capture.read_text(encoding="utf-8").splitlines()
    assert arguments[:3] == [
        "-m",
        "ti_current_repair.repeatability_v2",
        "initial-submit",
    ]
    assert arguments[arguments.index("--receipt") + 1] == str(recovery_receipt)
    assert not recovery_receipt.exists()


def test_recover_initial_wave_refuses_existing_new_receipt(tmp_path: Path) -> None:
    package = Path(__file__).resolve().parents[1]
    submit = package / "hpc" / "submit.sh"
    python, capture = _fake_submit_python(tmp_path)
    previous_receipt = tmp_path / "submitted_job_ids.failed.tsv"
    previous_receipt.write_text("stage\tjob_id\tdependency\n", encoding="utf-8")
    recovery_receipt = tmp_path / "submitted_job_ids.recovery.tsv"
    recovery_receipt.write_text("existing\n", encoding="utf-8")
    env = {
        **os.environ,
        "PYTHON_BIN": str(python),
        "LOADEDMODULES": "SimNIBS/4.6.0-foss-2025b",
        "V2_PROFILE": str(tmp_path / "operational_profile.json"),
        "V2_LOG_ROOT": str(tmp_path / "logs"),
        "V2_SUBMISSION_RECEIPT": str(recovery_receipt),
        "V2_PREVIOUS_SUBMISSION_RECEIPT": str(previous_receipt),
        "V2_RECOVERY_CONFIRMATION": "recover-full-initial-wave-810",
        "SIMNIBS_MODULE": "SimNIBS/4.6.0-foss-2025b",
        "EXPECTED_SIMNIBS_VERSION": "4.6.0",
    }

    result = subprocess.run(
        ["bash", str(submit), "recover-initial-wave"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "Recovery receipt already exists" in result.stderr
    assert not capture.exists()


def test_recover_initial_wave_refuses_empty_new_receipt(tmp_path: Path) -> None:
    package = Path(__file__).resolve().parents[1]
    submit = package / "hpc" / "submit.sh"
    python, capture = _fake_submit_python(tmp_path)
    previous_receipt = tmp_path / "submitted_job_ids.failed.tsv"
    previous_receipt.write_text("stage\tjob_id\tdependency\n", encoding="utf-8")
    env = {
        **os.environ,
        "PYTHON_BIN": str(python),
        "LOADEDMODULES": "SimNIBS/4.6.0-foss-2025b",
        "V2_PROFILE": str(tmp_path / "operational_profile.json"),
        "V2_LOG_ROOT": str(tmp_path / "logs"),
        "V2_SUBMISSION_RECEIPT": "",
        "V2_PREVIOUS_SUBMISSION_RECEIPT": str(previous_receipt),
        "V2_RECOVERY_CONFIRMATION": "recover-full-initial-wave-810",
        "SIMNIBS_MODULE": "SimNIBS/4.6.0-foss-2025b",
        "EXPECTED_SIMNIBS_VERSION": "4.6.0",
    }

    result = subprocess.run(
        ["bash", str(submit), "recover-initial-wave"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "non-empty new recovery receipt" in result.stderr
    assert not capture.exists()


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
