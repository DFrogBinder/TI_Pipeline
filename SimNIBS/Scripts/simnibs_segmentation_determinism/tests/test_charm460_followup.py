from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np

import simnibs_segmentation_determinism.workflow as workflow
from simnibs_segmentation_determinism.settings import ExperimentConfig, scope_payload
from simnibs_segmentation_determinism.workflow import (
    collect,
    initialize,
    run_repeat,
    runtime_preflight,
    status,
)


PACKAGE = Path(__file__).resolve().parents[1]
HPC = PACKAGE / "hpc"
SUBMITTER = HPC / "submit_charm460.sh"
CAMPAIGN = "charm460_native_v1"
ARM = "simnibs460_charm"


def _followup_config(configured_experiment):
    return replace(
        configured_experiment,
        campaign=CAMPAIGN,
        output_root=configured_experiment.output_root.parent / "charm460-native",
    )


def _save_map(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(
        np.full((2, 2, 2), value, dtype=np.uint8),
        np.eye(4),
    )
    image.set_qform(np.eye(4), code=1)
    image.set_sform(np.eye(4), code=1)
    nib.save(image, str(path))


def _install_workflow_evidence(config) -> None:
    ready = runtime_preflight(config)
    receipt_root = config.output_root / "_pipeline/module_preflight"
    receipt_root.mkdir(parents=True, exist_ok=True)
    (receipt_root / "simnibs460.json").write_text(
        json.dumps(ready), encoding="utf-8"
    )
    workflow_root = config.output_root / "_pipeline/workflow"
    workflow_root.mkdir(parents=True, exist_ok=True)
    (workflow_root / "submission.json").write_text(
        json.dumps(
            {
                "status": "submitted",
                "jobs": {
                    "module_preflight_460": "1",
                    "simnibs460_charm_array": "2",
                    "collector": "3",
                },
            }
        ),
        encoding="utf-8",
    )


def _install_repeat_receipts(config, monkeypatch) -> None:
    receipts = {}
    for repeat in range(1, 11):
        root = config.output_root / ARM / f"repeat_{repeat:03d}"
        path = root / "tissue_labeling_upsampled.nii.gz"
        _save_map(path, 2)
        receipt = {
            "status": "complete",
            "arm": ARM,
            "repeat_index": repeat,
            "attempt": 1,
            "artifact": {
                "relative_path": "tissue_labeling_upsampled.nii.gz",
                "sha256": "fixture",
                "size_bytes": path.stat().st_size,
            },
        }
        (root / "complete.json").write_text(json.dumps(receipt), encoding="utf-8")
        receipts[repeat] = receipt

    def validate(request):
        assert request.arm == ARM
        assert request.software_environment == "SimNIBS/4.6.0-foss-2025b"
        return receipts[request.repeat_index]

    monkeypatch.setattr(workflow, "validate_charm_repeat", validate)


def test_campaign_mode_has_one_version_ten_repeats_and_isolated_root(monkeypatch):
    monkeypatch.setenv("SEGDET_CAMPAIGN", CAMPAIGN)

    config = ExperimentConfig.from_env()
    payload = scope_payload(config)

    assert config.output_root.as_posix() == (
        "/mnt/parscratch/users/cop23bi/segmentation_determinism_charm460_v1"
    )
    assert config.extension_root.as_posix().endswith(
        "/extensions/segmentation_determinism_charm460_v1"
    )
    assert payload["campaign"] == CAMPAIGN
    assert payload["versions"] == 1
    assert payload["repeats_per_arm"] == 10
    assert payload["scientific_segmentation_tasks"] == 10
    assert payload["scheduler_tasks"] == 12
    assert payload["modules"] == {"simnibs460": "SimNIBS/4.6.0-foss-2025b"}


def test_original_campaign_config_receipt_remains_byte_compatible():
    config = ExperimentConfig.defaults(Path("/canonical/scripts"))
    payload = workflow._config_payload(config)
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    assert digest == "307b6dfb28ca9885590794bd7f842d6c03c529ab9b8d96017e7384717c57e508"
    assert "campaign" not in payload
    assert "simnibs460_module" not in payload


def test_followup_run_and_collection_require_only_ten_native_460_receipts(
    configured_experiment, monkeypatch
):
    config = _followup_config(configured_experiment)
    initialize(config)
    captured = []
    monkeypatch.setattr(
        workflow,
        "run_charm_repeat",
        lambda request: captured.append(request) or {"repeat_index": request.repeat_index},
    )

    assert run_repeat(config, arm=ARM, array_index=9)["repeat_index"] == 10
    assert captured[0].arm == ARM
    assert captured[0].software_environment == "SimNIBS/4.6.0-foss-2025b"

    _install_workflow_evidence(config)
    _install_repeat_receipts(config, monkeypatch)
    result = collect(config)

    assert result["status"] == "complete"
    assert result["validated_repeats"] == 10
    assert status(config)["state"] == "complete"
    manifest = json.loads(
        (config.output_root / "analysis/determinism_manifest.json").read_text()
    )
    assert set(manifest["arms"]) == {ARM}
    assert manifest["arms"][ARM]["repeat_count"] == 10


def _fake_scheduler(tmp_path: Path):
    log = tmp_path / "sbatch.log"
    state = tmp_path / "sbatch.count"
    fake = tmp_path / "fake-sbatch"
    fake.write_text(
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        'printf "%s\\n" "$*" >> "$FAKE_SBATCH_LOG"\n'
        'count=0; [[ -f "$FAKE_SBATCH_STATE" ]] && count=$(cat "$FAKE_SBATCH_STATE")\n'
        'count=$((count + 1)); printf "%s\\n" "$count" > "$FAKE_SBATCH_STATE"\n'
        'printf "%s\\n" "$((920000 + count))"\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    return fake, log, state


def _fake_python(tmp_path: Path) -> Path:
    fake = tmp_path / "fake-python"
    fake.write_text(
        "#!/bin/bash\n"
        'if [[ "${1:-}" == "-" ]]; then exec python3 "$@"; fi\n'
        'last="${!#}"\n'
        'printf \'{"status":"ready","command":"%s"}\\n\' "$last"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    return fake


def _run_submitter(command: str, tmp_path: Path, fake, log, state):
    env = {
        **os.environ,
        "SBATCH_BIN": str(fake),
        "FAKE_SBATCH_LOG": str(log),
        "FAKE_SBATCH_STATE": str(state),
        "SEGDET_DATASET_ROOT": str(tmp_path / "dataset"),
        "SEGDET_CHARM460_ROOT": str(tmp_path / "staging"),
        "PYTHON_BIN": str(_fake_python(tmp_path)),
    }
    return subprocess.run(
        ["bash", str(SUBMITTER), command],
        cwd=str(PACKAGE.parent),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_followup_submitter_builds_one_preflight_array_collector_graph(tmp_path):
    fake, log, state = _fake_scheduler(tmp_path)

    results = {}
    for command in ("scope", "preflight", "init", "status"):
        result = _run_submitter(command, tmp_path, fake, log, state)
        assert result.returncode == 0, result.stderr
        results[command] = result
    assert not log.exists()
    assert json.loads(results["preflight"].stdout) == {
        "status": "ready",
        "command": "preflight",
    }
    assert "Scope:" not in results["preflight"].stdout

    first = _run_submitter("run", tmp_path, fake, log, state)
    second = _run_submitter("run", tmp_path, fake, log, state)

    assert first.returncode == 0, first.stderr
    assert second.returncode != 0
    calls = log.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 3
    assert "module_preflight_460.slurm" in calls[0]
    assert "charm460_array.slurm" in calls[1]
    assert "--array=0-9%10" in calls[1]
    assert "--dependency=afterok:920001" in calls[1]
    assert "collect_charm460.slurm" in calls[2]
    assert "--dependency=afterany:920002" in calls[2]
    assert all("--open-mode=append" in call for call in calls)
