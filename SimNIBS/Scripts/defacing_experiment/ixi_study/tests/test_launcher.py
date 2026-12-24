import subprocess
import pytest

from defacing_experiment.ixi_study import launcher as slurm
from defacing_experiment.ixi_study.study import Study
from defacing_experiment.ixi_study.execution import waves
from ti_current_repair.repeatability_v2.production_controller import (
    read_submission_receipt,
)


class Scheduler:
    def __init__(self):
        self.commands = []
        self.queue = ""
        self.accounting = ""

    def __call__(self, cmd, **kwargs):
        if cmd[0] == "squeue":
            output = self.queue
        elif cmd[0] == "sacct":
            output = self.accounting
        else:
            self.commands.append(cmd)
            output = f"{100 + len(self.commands)};stanage\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=output, stderr="")


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    study = Study(tmp_path)
    scheduler = Scheduler()
    monkeypatch.setattr(
        slurm,
        "preflight",
        lambda *args, **kw: {"ready": True, "prepared_sha256": "abc"},
    )
    monkeypatch.setattr(
        slurm, "prepared", lambda *args, **kw: {"sha256": "abc", "review_sha256": "def"}
    )
    monkeypatch.setattr(
        slurm,
        "inspect_results",
        lambda *a, **kw: {
            "complete": True,
            "invalid": {},
            "missing": {},
            "valid": kw["batch"].count,
        },
    )
    return study, scheduler


def test_ordered_full_run(campaign):
    study, scheduler = campaign
    slurm.launch(study, "submit", runner=scheduler)
    with pytest.raises(ValueError, match="already"):
        slurm.launch(study, "submit", runner=scheduler)
    assert len(scheduler.commands) == 2
    for i, batch in enumerate(waves()[:-1]):
        worker, controller = scheduler.commands[i * 2 : i * 2 + 2]
        assert f"--array=0-{batch.count - 1}%50" in worker
        assert f"--dependency=afterok:{101 + 2 * i}" in controller
        assert "IXI_STAGE=" + batch.name in " ".join(worker)
        assert "SimNIBS/4.6.0-foss-2025b" in " ".join(worker)
        slurm.launch(study, "controller", batch.name, runner=scheduler)
    assert len(scheduler.commands) == 21
    assert not any(arg.startswith("--array") for arg in scheduler.commands[-1])
    assert len(read_submission_receipt(study.root / "submitted_job_ids.tsv")) == 21


def test_interrupted_submission_is_blocked(campaign):
    study, scheduler = campaign

    def lost(cmd, **kwargs):
        scheduler(cmd, **kwargs)
        raise TimeoutError("lost reply")

    with pytest.raises(TimeoutError):
        slurm.launch(study, "submit", runner=lost)
    with pytest.raises(ValueError, match="unresolved"):
        slurm.launch(study, "resume", runner=scheduler)
    assert len(scheduler.commands) == 1


def test_resume_blocks_active_or_unknown_job_and_retries_only_missing(
    campaign, monkeypatch
):
    study, scheduler = campaign
    slurm.launch(study, "submit", runner=scheduler)
    scheduler.queue = "101\n"
    with pytest.raises(ValueError, match="active"):
        slurm.launch(study, "resume", runner=scheduler)
    scheduler.queue = ""
    with pytest.raises(ValueError, match="accounting"):
        slurm.launch(study, "resume", runner=scheduler)
    scheduler.accounting = (
        "".join(f"101_{i}|COMPLETED|0:0\n" for i in range(240)) + "102|CANCELLED|0:0\n"
    )
    monkeypatch.setattr(
        slurm,
        "inspect_results",
        lambda *a, **kw: {
            "complete": False,
            "invalid": {},
            "missing": {"charm": ["IXI100/original/MRI_Deface"]},
            "valid": 239,
        },
    )
    monkeypatch.setattr(
        slurm,
        "tasks",
        lambda _: {
            "charm": [type("Unit", (), {"key": f"unit{i}"}) for i in range(240)]
        },
    )
    monkeypatch.setattr(
        slurm,
        "prepared",
        lambda *args, **kw: {"sha256": "abc", "review_sha256": "def", "subjects": []},
    )
    with pytest.raises(ValueError, match="missing"):
        slurm.launch(study, "resume", runner=scheduler)
    monkeypatch.setattr(
        slurm,
        "inspect_results",
        lambda *a, **kw: {
            "complete": False,
            "invalid": {},
            "missing": {"charm": ["unit3", "unit7"]},
            "valid": 238,
        },
    )
    slurm.launch(study, "resume", runner=scheduler)
    assert "--array=3,7%50" in scheduler.commands[-2]
    assert "--dependency=afterok:103" in scheduler.commands[-1]
    assert len(scheduler.commands) == 4


def test_failed_validation_blocks_successor(campaign, monkeypatch):
    study, scheduler = campaign
    slurm.launch(study, "submit", runner=scheduler)
    monkeypatch.setattr(
        slurm,
        "inspect_results",
        lambda *a, **kw: {
            "complete": False,
            "invalid": {"one": "bad checksum"},
            "missing": {},
        },
    )
    with pytest.raises(ValueError, match="incomplete"):
        slurm.launch(study, "controller", "charm", runner=scheduler)
    assert len(scheduler.commands) == 2


@pytest.mark.parametrize("restart,expected", [(0, 0), (1, 23)])
def test_worker_one_retry(tmp_path, restart, expected):
    import os
    from defacing_experiment.ixi_study.study import HERE

    calls = tmp_path / "calls"
    for tool, script in [
        ("module", "exit 0"),
        ("python", "exit 23"),
        ("scontrol", 'echo "$@" >> "$TRACE"'),
    ]:
        path = tmp_path / tool
        path.write_text("#!/bin/bash\n" + script + "\n")
        path.chmod(0o755)
    env = dict(
        os.environ,
        PATH=str(tmp_path) + ":" + os.environ["PATH"],
        TRACE=str(calls),
        SLURM_RESTART_COUNT=str(restart),
        SLURM_JOB_ID="126",
        SLURM_ARRAY_JOB_ID="123",
        SLURM_ARRAY_TASK_ID="4",
        IXI_STAGE="mesh_2",
        IXI_PROFILE=str(tmp_path),
        IXI_PIPELINE_DIR=str(tmp_path),
        SIMNIBS_MODULE="SimNIBS/4.6.0-foss-2025b",
        EXPECTED_SIMNIBS_VERSION="4.6.0",
    )
    result = subprocess.run(["bash", HERE / "worker.slurm"], env=env, cwd=tmp_path)
    assert result.returncode == expected
    if restart == 0:
        assert calls.read_text() == "requeue 123_4\n"
    else:
        assert not calls.exists()


def test_uncertain_controller_acceptance_blocks_resubmission(campaign):
    study, scheduler = campaign

    def lost(cmd, **kwargs):
        result = scheduler(cmd, **kwargs)
        if len(scheduler.commands) == 2:
            raise TimeoutError("lost reply")
        return result

    with pytest.raises(TimeoutError):
        slurm.launch(study, "submit", runner=lost)
    with pytest.raises(ValueError, match="unresolved"):
        slurm.launch(study, "resume", runner=scheduler)
    assert len(scheduler.commands) == 2


def test_rejected_array_can_be_retried(campaign, monkeypatch):
    study, scheduler = campaign

    def rejected(cmd, **kw):
        raise subprocess.CalledProcessError(
            1,
            cmd,
            stderr="sbatch: error: Batch job submission failed: invalid partition",
        )

    with pytest.raises(subprocess.CalledProcessError):
        slurm.launch(study, "submit", runner=rejected)
    monkeypatch.setattr(
        slurm,
        "inspect_results",
        lambda *a, **kw: {
            "complete": False,
            "invalid": {},
            "missing": {"charm": [f"unit{i}" for i in range(240)]},
            "valid": 0,
        },
    )
    monkeypatch.setattr(
        slurm,
        "tasks",
        lambda _: {
            "charm": [type("Unit", (), {"key": f"unit{i}"}) for i in range(240)]
        },
    )
    monkeypatch.setattr(
        slurm,
        "prepared",
        lambda *args, **kw: {"sha256": "abc", "review_sha256": "def", "subjects": []},
    )
    slurm.launch(study, "resume", runner=scheduler)
    assert "--array=0-239%50" in scheduler.commands[0]
    assert (study.root / "rejected/charm.json").is_file()
