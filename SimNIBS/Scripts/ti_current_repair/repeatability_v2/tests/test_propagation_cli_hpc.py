from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from ti_current_repair.repeatability_v2.propagation_cli import (
    _load_if_complete,
    main,
)
from ti_current_repair.repeatability_v2.propagation_config import (
    load_propagation_config,
)
from ti_current_repair.repeatability_v2.propagation_submit import (
    build_submission_plan,
    submit_propagation,
)
from ti_current_repair.repeatability_v2.tests.test_propagation_campaign import (
    _fixture,
)


def test_submission_plan_has_exact_full_and_pilot_scope(tmp_path: Path) -> None:
    config_path, _ = _fixture(tmp_path)
    config = load_propagation_config(config_path)
    assert main(["preflight", "--config", str(config_path)]) == 0

    full = build_submission_plan(config, mode="full", sbatch_bin="sbatch")
    assert full["status"] == "dry_run"
    assert full["simulation_array"] == "0-19%10"
    assert full["extraction_array"] == "0-19%10"
    assert full["simulations"] == 20
    assert full["component_solves"] == 40
    assert len(full["commands"]) == 3
    assert "afterok:${SIMULATION_JOB_ID}" in full["commands"][1]
    assert "afterok:${EXTRACTION_JOB_ID}" in full["commands"][2]

    pilot = build_submission_plan(config, mode="pilot", sbatch_bin="sbatch")
    assert pilot["simulation_array"] == "0"
    assert pilot["extraction_array"] == "0"
    assert len(pilot["commands"]) == 2
    assert pilot["collect_and_analyse"] is False


def test_cli_submit_is_dry_run_by_default(
    tmp_path: Path, capsys
) -> None:
    config_path, _ = _fixture(tmp_path)
    assert main(["preflight", "--config", str(config_path)]) == 0
    capsys.readouterr()
    assert main(["submit", "--config", str(config_path), "--mode", "full"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["submitted"] is False
    assert payload["status"] == "dry_run"
    assert payload["simulation_array"] == "0-19%10"


def test_submission_rejects_preflight_from_different_implementation(
    tmp_path: Path,
) -> None:
    config_path, _ = _fixture(tmp_path)
    config = load_propagation_config(config_path)
    assert main(["preflight", "--config", str(config_path)]) == 0
    preflight = json.loads(
        config.output.preflight_summary.read_text(encoding="utf-8")
    )
    preflight["implementation_sha256"] = "0" * 64
    config.output.preflight_summary.write_text(
        json.dumps(preflight, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="stale or has the wrong scope"):
        build_submission_plan(config, mode="full", sbatch_bin="sbatch")


def test_hpc_scripts_have_valid_shell_syntax() -> None:
    root = Path(__file__).resolve().parents[1] / "propagation_hpc"
    for script in root.glob("*.slurm"):
        subprocess.run(["bash", "-n", str(script)], check=True)
    subprocess.run(["bash", "-n", str(root / "submit.sh")], check=True)


def test_validation_rejects_tampered_hash_bound_output(tmp_path: Path) -> None:
    output = tmp_path / "task" / "TI.msh"
    output.parent.mkdir(parents=True)
    output.write_bytes(b"original")
    receipt = tmp_path / "task" / "task_manifest.json"
    receipt.write_text(
        json.dumps(
            {
                "status": "complete",
                "outputs": [
                    {
                        "path": str(output),
                        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert _load_if_complete(
        receipt,
        {"status": "complete"},
        record_groups={"outputs": 1},
    )

    output.write_bytes(b"tampered")
    assert not _load_if_complete(
        receipt,
        {"status": "complete"},
        record_groups={"outputs": 1},
    )


def test_partial_submission_is_receipted_before_error(
    tmp_path: Path,
) -> None:
    config_path, _ = _fixture(tmp_path)
    config = load_propagation_config(config_path)
    assert main(["preflight", "--config", str(config_path)]) == 0
    calls = 0

    def runner(command, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return subprocess.CompletedProcess(command, 0, stdout="12345\n", stderr="")
        raise subprocess.CalledProcessError(1, command, stderr="submission failed")

    try:
        submit_propagation(
            config,
            mode="pilot",
            submit=True,
            command_runner=runner,
        )
    except subprocess.CalledProcessError:
        pass
    else:
        raise AssertionError("expected extraction submission to fail")
    receipt = json.loads(
        (
            config.output.root / "campaign/pilot_submission_receipt.json"
        ).read_text(encoding="utf-8")
    )
    assert receipt["status"] == "submission_failed"
    assert receipt["job_ids"] == {"simulation": "12345"}
    assert receipt["submitted_commands"] == 1
