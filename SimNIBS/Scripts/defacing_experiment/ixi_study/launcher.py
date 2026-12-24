"""Stanage candidate. Use v2 Slurm command construction, receipts and wave advancement."""

import getpass
import os
import subprocess

from CamCan_Experiment.charm_segmentation_batch.mesh_collected_segmentations import (
    write_json_atomic,
)
from ti_current_repair.repeatability_v2 import production_controller as pc
from ti_current_repair.repeatability_v2.orchestration import StageSpec

from .execution import inspect_results, wave, waves
from .preparation import prepared
from .records import lock
from .study import HERE, MODULE, VERSION, preflight, read_json, tasks

CONTRACT = pc.ControllerContract(MODULE, VERSION, "IXI", "ixi")
TERMINAL = {
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
}


def specs(batch, key=None, indices=None):
    if batch.stage == "validate":
        cpus, memory, walltime = 1, 8, "08:00:00"
    else:
        cpus, memory, walltime = 8, 32, "08:00:00"
    stage = StageSpec(
        batch.name, batch.count, (), cpus, memory, walltime, min(50, batch.count)
    )
    name = key or batch.name
    job = pc.WaveJob(
        name,
        batch.name,
        0,
        batch.count - 1,
        stage.concurrency,
        cpus,
        memory,
        walltime,
        array_indices=indices,
    )
    return stage, pc.WaveSpec(
        name, (name,), (job,), attach_controller=batch.stage != "validate"
    )


def check_wave(study, manifest, batch):
    report = inspect_results(study, manifest, verify_outputs=True, batch=batch)
    if not report["complete"] or report["valid"] != batch.count:
        raise ValueError(
            f"incomplete or invalid wave {batch.name} - {report['missing']} {report['invalid']}"
        )
    return {"wave": batch.name, "validated": batch.count}


def release(study, receipt, batch, key, indices, runner):
    stage, spec = specs(batch, key, indices)
    logs = study.root / "logs"
    logs.mkdir(exist_ok=True)
    intent = study.root / "submissions" / f"{key}.json"
    if intent.exists() or key in pc.read_submission_receipt(receipt):
        raise ValueError(f"Wave {key} already submitted")
    write_json_atomic(
        intent, {"stage": batch.name, "indices": list(indices or range(batch.count))}
    )

    def submit_command(command, **kwargs):
        job_key = key
        job_intent = intent
        if any(arg.startswith("--dependency=") for arg in command):
            job_key = "controller_after_" + key
            job_intent = study.root / "controllers" / f"{job_key}.json"
            write_json_atomic(job_intent, {"stage": batch.name, "depends_on": key})
        # Slurm --export=ALL gives inherited variables precedence over overrides.
        kwargs["env"] = {
            k: v for k, v in os.environ.items() if not k.startswith("IXI_")
        }
        # The v2 submitter builds arrays. IXI validation is a single ordinary job.
        if batch.stage == "validate":
            command = [
                arg.replace("%A_%a", "%j")
                for arg in command
                if not arg.startswith("--array=")
            ]
        if any(arg.startswith("--dependency=") for arg in command):
            command.insert(1, "--kill-on-invalid-dep=yes")
        try:
            return runner(command, **kwargs)
        except subprocess.CalledProcessError as exc:
            # Only a definitive rejection can be retried without accounting evidence.
            if not exc.stdout and "Batch job submission failed" in (exc.stderr or ""):
                rejected = study.root / "rejected" / job_intent.name
                if job_key not in pc.read_submission_receipt(receipt):
                    rejected.parent.mkdir(exist_ok=True)
                    job_intent.rename(rejected)
            raise

    return pc.release_wave_with_controller(
        wave=spec,
        receipt_path=receipt,
        profile_path=study.root,
        worker_script=HERE / "worker.slurm",
        controller_script=HERE / "controller.slurm",
        log_root=logs,
        simnibs_module=MODULE,
        python_bin="python",
        stage_plan=(stage,),
        contract=CONTRACT,
        sbatch_options={
            "environment_prefix": "IXI",
            "job_name_prefix": "ixi",
            "extra_exports": {
                "IXI_PIPELINE_DIR": str(HERE.parents[1]),
                "SIMNIBS_MODULE": MODULE,
                "EXPECTED_SIMNIBS_VERSION": VERSION,
            },
        },
        command_runner=submit_command,
    )


def require_terminal(rows, intents, runner):
    """Require accounting evidence for every submitted array element and controller."""
    jobs = {row.job_id: key for key, row in rows.items()}
    active = runner(
        ["squeue", "--noheader", "--user", getpass.getuser(), "--format=%A"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    if jobs.keys() & set(active):
        raise ValueError(f"IXI jobs still active - {sorted(jobs.keys() & set(active))}")
    accounting = runner(
        ["sacct", "-X", "-n", "-P", "-j", ",".join(jobs), "-o", "JobID,State,ExitCode"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    observed = set()
    for line in accounting.splitlines():
        job, state, exit_code = line.split("|")
        job_id = job.split("_")[0]
        if job_id not in jobs:
            continue
        if state.split()[0].rstrip("+") not in TERMINAL or not exit_code:
            raise ValueError(f"Job {job} has no terminal state")
        observed.add(job)
    expected = set()
    for job, key in jobs.items():
        if key.startswith("controller_after_") or intents[key]["stage"] == "validate":
            expected.add(job)
        else:
            expected.update(f"{job}_{index}" for index in intents[key]["indices"])
    if not expected.issubset(observed):
        raise ValueError(
            f"Missing terminal accounting for {len(expected - observed)} tasks"
        )


def resume(study, manifest, receipt, rows, intents, runner):
    if rows:
        require_terminal(rows, intents, runner)
    for batch in waves():
        previous = [
            key for key, intent in intents.items() if intent["stage"] == batch.name
        ]
        previous.extend(
            p.stem
            for p in (study.root / "rejected").glob("*.json")
            if read_json(p)["stage"] == batch.name
        )
        if batch.stage == "validate":
            if (study.root / "validated.json").exists():
                from .execution import validate

                return validate(study)
            indices = None
        else:
            report = inspect_results(study, manifest, verify_outputs=True, batch=batch)
            if report["invalid"]:
                raise ValueError(
                    f"Invalid results require investigation - {report['invalid']}"
                )
            if report["complete"] and report["valid"] == batch.count:
                continue
            missing = set(report["missing"][batch.stage])
            units = tasks(manifest["subjects"])[batch.stage]
            indices = tuple(
                i
                for i in range(batch.count)
                if str(units[batch.start + i].key) in missing
            )
            if not indices or len(indices) != len(missing):
                raise ValueError(f"Inconsistent missing task list for {batch.name}")
            if len(indices) == batch.count:
                indices = None
        key = f"{batch.name}-retry{len(previous) + 1}" if previous else batch.name
        return release(study, receipt, batch, key, indices, runner)


def advance(study, manifest, receipt, completed, intents, runner):
    batch = wave(intents[completed]["stage"])
    ordered = waves()
    index = ordered.index(batch)
    if batch.stage == "validate" or any(
        item["stage"] == ordered[index + 1].name for item in intents.values()
    ):
        raise ValueError("No successor or successor already released")
    if os.environ.get("SLURM_JOB_ID"):
        row = pc.read_submission_receipt(receipt)["controller_after_" + completed]
        if row.job_id != os.environ["SLURM_JOB_ID"]:
            raise ValueError("Controller job ID differs from receipt")
    plan = tuple(
        specs(item, completed if item == batch else None)[1] for item in ordered
    )
    return pc.advance_controller(
        profile=study,
        completed_wave_key=completed,
        receipt_path=receipt,
        wave_plan=plan,
        validate_stage=lambda profile, key: check_wave(profile, manifest, batch),
        release_wave=lambda following: release(
            study, receipt, wave(following.key), following.key, None, runner
        ),
    )


def launch(study, action, completed=None, *, runner=subprocess.run):
    receipt = study.root / "submitted_job_ids.tsv"
    with lock(study.root / ".submission.lock"):
        if action == "submit" and receipt.exists():
            raise ValueError(
                "Study already submitted. Inspect status and use resume for recovery"
            )
        if action in ("submit", "resume"):
            report = preflight(study, stanage=True)
            if not report["ready"]:
                raise ValueError(f"Stanage preflight failed - {report['errors']}")
        manifest = prepared(study)
        binding = {"study": manifest["sha256"], "review": manifest["review_sha256"]}
        if action == "submit":
            if (study.root / "results").exists() or (
                study.root / "submissions"
            ).exists():
                raise ValueError("Existing IXI outputs or submission intents")
            pc.initialize_submission_receipt(receipt)
            write_json_atomic(study.root / "campaign.json", binding)
            return release(study, receipt, waves()[0], "charm", None, runner)
        if read_json(study.root / "campaign.json") != binding:
            raise ValueError("Campaign provenance changed")
        rows = pc.read_submission_receipt(receipt)
        intents = {
            p.stem: read_json(p) for p in (study.root / "submissions").glob("*.json")
        }
        controllers = {p.stem for p in (study.root / "controllers").glob("*.json")}
        expected = set(intents) | controllers
        if expected - rows.keys():
            raise ValueError(
                f"unresolved submission - {sorted(expected - rows.keys())}"
            )
        if rows.keys() - expected or controllers - {
            "controller_after_" + k for k in intents
        }:
            raise ValueError("Unrecognised submission receipt")
        if action == "resume":
            return resume(study, manifest, receipt, rows, intents, runner)
        if action == "controller":
            return advance(study, manifest, receipt, completed, intents, runner)
        raise ValueError(f"Unknown action {action}")
