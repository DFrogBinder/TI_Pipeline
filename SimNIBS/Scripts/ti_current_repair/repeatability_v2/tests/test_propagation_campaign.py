from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from ti_current_repair.repeatability_v2.config import CANONICAL_SUBJECTS
from ti_current_repair.repeatability_v2.propagation_campaign import (
    preflight_propagation,
    read_propagation_tasks,
    run_propagation_task,
)
from ti_current_repair.repeatability_v2.propagation_config import (
    load_propagation_config,
)


TARGETS = (
    ("left_hippocampus", "left-hippocampus"),
    ("right_m1", "right-m1"),
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixture(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    mesh_root = tmp_path / "mesh_campaign"
    manifest = mesh_root / "campaign" / "task_manifest.tsv"
    preflight = mesh_root / "campaign" / "preflight.json"
    manifest.parent.mkdir(parents=True)
    fields = (
        "task_id",
        "subject_id",
        "realization_id",
        "task_key",
        "label_path",
        "label_sha256",
        "label_bytes",
        "mesh_path",
        "result_path",
        "config_sha256",
        "status",
        "message",
    )
    mesh_config_sha = "a" * 64
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for index, subject in enumerate(CANONICAL_SUBJECTS):
            root = mesh_root / "subjects" / subject / "seg_001"
            label = root / "label.nii.gz"
            mesh = root / "anat" / f"m2m_{subject}" / f"{subject}.msh"
            result = mesh_root / "results" / f"{subject}__seg_001.json"
            label.parent.mkdir(parents=True, exist_ok=True)
            mesh.parent.mkdir(parents=True, exist_ok=True)
            label.write_bytes(f"label-{subject}".encode())
            mesh.write_bytes(f"mesh-{subject}".encode())
            label_sha = _sha(label)
            mesh_sha = _sha(mesh)
            _write_json(
                result,
                {
                    "status": "complete",
                    "subject": subject,
                    "realization_id": "seg_001",
                    "task_key": f"{subject}__seg_001",
                    "config_sha256": mesh_config_sha,
                    "label_sha256_after": label_sha,
                    "mesh_path": str(mesh),
                    "mesh_bytes": mesh.stat().st_size,
                    "mesh_sha256": mesh_sha,
                    "expected_simnibs_version": "4.0.1",
                    "simnibs_version": "4.0.1",
                },
            )
            writer.writerow(
                {
                    "task_id": index,
                    "subject_id": subject,
                    "realization_id": "seg_001",
                    "task_key": f"{subject}__seg_001",
                    "label_path": label,
                    "label_sha256": label_sha,
                    "label_bytes": label.stat().st_size,
                    "mesh_path": mesh,
                    "result_path": result,
                    "config_sha256": mesh_config_sha,
                    "status": "ready",
                    "message": "ready",
                }
            )
    _write_json(
        preflight,
        {
            "status": "ready",
            "tasks": 10,
            "tasks_expected": 10,
            "ready": 10,
            "blocked": 0,
            "config_sha256": mesh_config_sha,
            "simulation_requested": False,
        },
    )

    inputs = tmp_path / "inputs"
    atlas_root = inputs / "atlases"
    cap_root = inputs / "caps"
    for subject in CANONICAL_SUBJECTS:
        atlas = atlas_root / f"{subject}.nii.gz"
        cap = cap_root / subject / "EEG10-10.csv"
        atlas.parent.mkdir(parents=True, exist_ok=True)
        cap.parent.mkdir(parents=True, exist_ok=True)
        atlas.write_bytes(f"atlas-{subject}".encode())
        cap.write_text(f"cap-{subject}\n", encoding="utf-8")
    targets_csv = Path(__file__).resolve().parents[3] / "utils" / "targets.csv"
    historical = inputs / "historical"
    historical.mkdir()

    output = tmp_path / "output"
    raw: dict[str, object] = {
        "schema_version": 1,
        "campaign_id": "test-propagation",
        "subjects": list(CANONICAL_SUBJECTS),
        "targets": [
            {"name": name, "montage_preset": preset}
            for name, preset in TARGETS
        ],
        "input": {
            "mesh_campaign_root": str(mesh_root),
            "mesh_task_manifest": str(manifest),
            "mesh_preflight_summary": str(preflight),
            "mesh_realization_id": "seg_001",
            "atlas_template": str(atlas_root / "{subject_id}.nii.gz"),
            "eeg_cap_template": str(cap_root / "{subject_id}" / "EEG10-10.csv"),
            "historical_collection_root": str(historical),
            "targets_csv": str(targets_csv),
        },
        "output": {
            "root": str(output),
            "task_manifest": "campaign/task_manifest.tsv",
            "preflight_summary": "campaign/preflight.json",
        },
        "software": {
            "expected_version": "4.0.1",
            "module": "SimNIBS/4.0.1-foss-2023a",
            "python": "python",
        },
        "conductivity_by_name": {
            "WM": 0.126,
            "GM": 0.276,
            "CSF": 1.65,
            "Skull": 0.01,
            "Scalp": 0.465,
            "Eye": 0.5,
            "Muscle": 0.16,
            "Saline": 1.4,
        },
        "conductivity_aliases": {
            "WM": ["WM"],
            "GM": ["GM"],
            "CSF": ["CSF"],
            "Skull": ["Skull", "Bone"],
            "Scalp": ["Scalp"],
            "Eye": ["Eye", "Eye_balls"],
            "Muscle": ["Muscle"],
            "Saline": ["Saline"],
        },
        "execution": {
            "expected_meshes": 10,
            "expected_simulations": 20,
            "partition": "sheffield",
            "cpus_per_task": 8,
            "memory": "32G",
            "time_limit": "04:00:00",
            "max_concurrent": 10,
        },
        "analysis": {
            "historical_version": "simnibs4",
            "historical_condition": "remesh",
            "historical_repeats": 40,
            "metric": "roi_median_v_per_m",
            "bootstrap_draws": 1000,
            "bootstrap_seed": 20261129,
        },
    }
    config_path = tmp_path / "config.json"
    _write_json(config_path, raw)
    return config_path, raw


def test_preflight_builds_exact_twenty_task_manifest(tmp_path: Path) -> None:
    config_path, _ = _fixture(tmp_path)
    config = load_propagation_config(config_path)
    summary = preflight_propagation(config, write=True)

    assert summary["status"] == "ready"
    assert summary["meshes"] == 10
    assert summary["simulations"] == 20
    assert summary["component_solves"] == 40
    assert summary["segmentation_rerun"] is False
    assert summary["meshing_tasks"] == 0
    tasks = read_propagation_tasks(config.output.task_manifest)
    assert len(tasks) == 20
    assert [(task.subject_id, task.target) for task in tasks[:3]] == [
        (CANONICAL_SUBJECTS[0], "left_hippocampus"),
        (CANONICAL_SUBJECTS[0], "right_m1"),
        (CANONICAL_SUBJECTS[1], "left_hippocampus"),
    ]
    assert all(task.status == "ready" for task in tasks)
    assert all(task.mesh_sha256 and task.atlas_sha256 and task.eeg_cap_sha256 for task in tasks)


def test_preflight_is_pure_when_write_is_false(tmp_path: Path) -> None:
    config_path, _ = _fixture(tmp_path)
    config = load_propagation_config(config_path)
    summary = preflight_propagation(config, write=False)
    assert summary["status"] == "ready"
    assert not config.output.root.exists()


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda raw: raw.update({"unexpected": 1}), "unknown field"),
        (
            lambda raw: raw["subjects"].append("sub-extra"),
            "expected_meshes",
        ),
        (
            lambda raw: raw["output"].update(
                {"root": raw["input"]["mesh_campaign_root"]}
            ),
            "overlaps",
        ),
        (
            lambda raw: raw["conductivity_aliases"]["Eye"].append("Bone"),
            "claimed by",
        ),
    ],
)
def test_config_fails_closed(
    tmp_path: Path, mutation, match: str
) -> None:
    config_path, raw = _fixture(tmp_path)
    mutation(raw)
    _write_json(config_path, raw)
    with pytest.raises(ValueError, match=match):
        config = load_propagation_config(config_path)
        preflight_propagation(config, write=False)


def test_preflight_rejects_stale_mesh_hash(tmp_path: Path) -> None:
    config_path, _ = _fixture(tmp_path)
    config = load_propagation_config(config_path)
    first = next(iter(config.input.mesh_campaign_root.glob("subjects/*/seg_001/anat/m2m_*/*.msh")))
    body = first.read_bytes()
    first.write_bytes(bytes([body[0] ^ 1]) + body[1:])
    with pytest.raises(ValueError, match="Mesh SHA-256"):
        preflight_propagation(config, write=False)


def test_preflight_rejects_missing_atlas_or_cap(tmp_path: Path) -> None:
    config_path, _ = _fixture(tmp_path)
    config = load_propagation_config(config_path)
    Path(config.input.atlas_template.format(subject_id=CANONICAL_SUBJECTS[0])).unlink()
    with pytest.raises(FileNotFoundError, match="atlas"):
        preflight_propagation(config, write=False)


def test_preflight_refuses_unowned_nonempty_output_root(tmp_path: Path) -> None:
    config_path, _ = _fixture(tmp_path)
    config = load_propagation_config(config_path)
    config.output.root.mkdir(parents=True)
    (config.output.root / "unrelated.txt").write_text("do not overwrite", encoding="utf-8")
    with pytest.raises(ValueError, match="not owned"):
        preflight_propagation(config, write=True)
    assert (config.output.root / "unrelated.txt").read_text(encoding="utf-8") == "do not overwrite"


def test_run_propagation_task_revalidates_inputs_and_reuses_native_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, _ = _fixture(tmp_path)
    config = load_propagation_config(config_path)
    preflight_propagation(config, write=True)
    observed: dict[str, object] = {}

    def fake_run_existing_head_task(**kwargs):
        observed.update(kwargs)
        return {"status": "complete", "subject": kwargs["task"].subject}

    monkeypatch.setattr(
        "ti_current_repair.repeatability_v2.propagation_campaign.run_existing_head_task",
        fake_run_existing_head_task,
    )
    adapter = type("Adapter", (), {"version": "4.0.1"})()
    result = run_propagation_task(config, 0, adapter=adapter)

    task = read_propagation_tasks(config.output.task_manifest)[0]
    assert result == {"status": "complete", "subject": CANONICAL_SUBJECTS[0]}
    assert observed["head_mesh"] == task.mesh_path
    assert observed["task_root"] == task.task_root
    assert observed["expected_version"] == "4.0.1"
    assert observed["adapter"] is adapter
    assert observed["input_provenance"]["stimulation"]["montage_preset"] == "left-hippocampus"
    assert observed["input_provenance"]["interpretation"] == (
        "paired_uncorrected_vs_corrected_segmentation_mesh_sensitivity"
    )
