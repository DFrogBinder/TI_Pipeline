from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from ti_current_repair.repeatability_v2.campaign_validation import (
    _validate_cache,
    expected_task_identities,
    stage_task_identities,
    validate_stage_outputs,
    validate_completed_campaign,
)
from ti_current_repair.repeatability_v2.execution import SimulationTask
from ti_current_repair.repeatability_v2.profile import OperationalProfile
from ti_current_repair.repeatability_v2.tests.test_cli_profile import _profile


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_task(
    profile: OperationalProfile,
    task: SimulationTask,
    geometry: dict[str, str],
    cache_manifest: Path | None = None,
) -> None:
    root = (
        profile.output_root
        / task.subject
        / task.target
        / task.condition
        / task.repeat_tag
    )
    root.mkdir(parents=True, exist_ok=True)
    attempt_root = root / "attempts" / "attempt_001"
    attempt_root.mkdir(parents=True)
    names = ["pair1_field.msh", "pair2_field.msh", "TI.msh"]
    if task.condition == "remesh":
        names = ["head.msh", "pair1_geometry.msh", "pair2_geometry.msh", *names]
    files = []
    for name in names:
        path = attempt_root / name
        path.write_text(f"{task.condition}-{name}", encoding="utf-8")
        files.append(path)
    manifest: dict[str, object] = {
        "schema_version": 2,
        "status": "complete",
        "simnibs_version": "4.6.0",
        "segmentation_policy": "reuse_approved_corrected_maps",
        "segmentation_source_version": "4.0.1",
        "subject": task.subject,
        "target": task.target,
        "condition": task.condition,
        "repeat": task.repeat,
        "repeat_tag": task.repeat_tag,
        "attempt": 1,
        "attempt_root": str(attempt_root),
        "geometry_sha256": geometry,
        "component_field_paths": {
            "1": str(attempt_root / "pair1_field.msh"),
            "2": str(attempt_root / "pair2_field.msh"),
        },
        "ti_msh_path": str(attempt_root / "TI.msh"),
        "electrode_placement_invoked": task.condition == "remesh",
        "outputs": [
            {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha(path)}
            for path in files
        ],
    }
    if task.condition == "remesh":
        manifest["source_hashes"] = {
            str(profile.subject_inputs[task.subject].corrected_segmentation): (
                profile.study_config.corrected_segmentation_sha256[task.subject]
            ),
            str(profile.subject_inputs[task.subject].atlas): (
                profile.study_config.atlas_sha256[task.subject]
            ),
            str(profile.targets_csv): profile.study_config.targets_csv_sha256,
        }
        manifest["component_geometry_paths"] = {
            "1": str(attempt_root / "pair1_geometry.msh"),
            "2": str(attempt_root / "pair2_geometry.msh"),
        }
        scaffold_manifest = (
            profile.cache_root
            / "_subject_scaffolds"
            / task.subject
            / "scaffold_manifest.json"
        )
        manifest["head_mesh_provenance"] = {
            "meshing_backend": "meshmesh",
            "settings_policy": "installation_charm_ini",
            "segmentation_rerun": False,
            "scaffold_manifest": str(scaffold_manifest.resolve()),
            "scaffold_manifest_sha256": _sha(scaffold_manifest),
            "authoritative_meshing_label": str(
                profile.subject_inputs[task.subject].corrected_segmentation.resolve()
            ),
            "authoritative_meshing_label_sha256": (
                profile.study_config.corrected_segmentation_sha256[task.subject]
            ),
        }
    else:
        assert cache_manifest is not None
        manifest["cache_manifest"] = str(cache_manifest)
        manifest["source_remesh_repeat"] = 1
    (root / "task_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    common = {
        "subject": task.subject,
        "target": task.target,
        "condition": task.condition,
        "repeat": task.repeat,
        "repeat_tag": task.repeat_tag,
        "simnibs_version": "4.6.0",
        "stored_field_dtype": "float64",
        "analysis_dtype": "float64",
        "roi_median_v_per_m": "0.2",
    }
    metrics = root / "_native_metrics"
    for outcome, filename, source in (
        ("ti_target", "ti_native_mesh_metrics.csv", attempt_root / "TI.msh"),
        (
            "tdcs_pair1_matched_target",
            "tdcs_pair1_matched_target_metrics.csv",
            attempt_root / "pair1_field.msh",
        ),
        (
            "tdcs_pair1_under_anode",
            "tdcs_pair1_under_anode_metrics.csv",
            attempt_root / "pair1_field.msh",
        ),
    ):
        _write_csv(
            metrics / filename,
            [
                {
                    **common,
                    "outcome_mode": outcome,
                    "source_msh_path": str(source),
                    "source_msh_sha256": _sha(source),
                }
            ],
        )
    geometry_paths = (
        {
            "1": attempt_root / "pair1_geometry.msh",
            "2": attempt_root / "pair2_geometry.msh",
        }
        if task.condition == "remesh"
        else {
            pair: Path(
                json.loads(cache_manifest.read_text(encoding="utf-8"))["pair_caches"][
                    pair
                ]
            )
            for pair in ("1", "2")
        }
    )
    _write_csv(
        metrics / "geometry_audit.csv",
        [
            {
                "subject": task.subject,
                "target": task.target,
                "condition": task.condition,
                "repeat": task.repeat,
                "repeat_tag": task.repeat_tag,
                "simnibs_version": "4.6.0",
                "pair": pair,
                "geometry_sha256": geometry[str(pair)],
                "geometry_path": str(geometry_paths[str(pair)]),
            }
            for pair in (1, 2)
        ],
    )
    derived = root / "_derived_qc"
    outputs = []
    for name in ("TImax.nii.gz", "pair1_magnitude.nii.gz"):
        path = derived / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("qc", encoding="utf-8")
        outputs.append({"path": str(path), "dtype": "float32", "role": "derived_qc"})
    (derived / "qc_receipt.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "status": "complete",
                "role": "derived_qc_only",
                "authoritative_metric_source": False,
                "outputs": outputs,
            }
        ),
        encoding="utf-8",
    )


def _write_scaffold(profile: OperationalProfile, subject: str) -> Path:
    root = profile.cache_root / "_subject_scaffolds" / subject
    attempt_root = root / "attempts" / "attempt_001"
    generated = (
        attempt_root
        / f"m2m_{subject}"
        / "label_prep"
        / "tissue_labeling_upsampled.nii.gz"
    )
    eeg_cap = (
        attempt_root / f"m2m_{subject}" / "eeg_positions" / "EEG10-10_UI_Jurak_2007.csv"
    )
    generated.parent.mkdir(parents=True, exist_ok=True)
    generated.write_text("bootstrap", encoding="utf-8")
    bootstrap_hash = _sha(generated)
    generated.write_bytes(
        profile.subject_inputs[subject].corrected_segmentation.read_bytes()
    )
    eeg_cap.parent.mkdir(parents=True, exist_ok=True)
    required_electrodes = ["C4", "CP2", "F6", "F8", "Fp2", "P7", "P8", "T7"]
    eeg_cap.write_text(
        "".join(f"Electrode,0,0,0,{name}\n" for name in required_electrodes),
        encoding="utf-8",
    )
    inputs = profile.subject_inputs[subject]
    corrected_hash = profile.study_config.corrected_segmentation_sha256[subject]
    temporary_mesh = attempt_root / f"m2m_{subject}" / f"{subject}.msh"
    receipt = {
        "schema_version": 3,
        "status": "ready",
        "simnibs_version": "4.6.0",
        "segmentation_policy": "reuse_approved_corrected_maps",
        "segmentation_source_version": "4.0.1",
        "subject": subject,
        "attempt": 1,
        "attempt_root": str(attempt_root),
        "source_hashes": {
            str(inputs.t1.resolve()): profile.source_image_sha256[subject]["t1"],
            str(inputs.t2.resolve()): profile.source_image_sha256[subject]["t2"],
            str(inputs.corrected_segmentation.resolve()): (
                profile.study_config.corrected_segmentation_sha256[subject]
            ),
        },
        "generated_label_sha256_before_corrected_install": bootstrap_hash,
        "generated_segmentation_authoritative": False,
        "generated_segmentation_role": "bootstrap_only_replaced_before_meshing",
        "authoritative_meshing_label": str(inputs.corrected_segmentation.resolve()),
        "authoritative_meshing_label_sha256": corrected_hash,
        "installed_corrected_label": str(generated.resolve()),
        "installed_corrected_label_sha256": corrected_hash,
        "eeg_cap": str(eeg_cap.resolve()),
        "eeg_cap_sha256": _sha(eeg_cap),
        "eeg_cap_generation_label_sha256": corrected_hash,
        "eeg_cap_geometry_policy": "generated_after_corrected_label_install",
        "required_electrodes": required_electrodes,
        "temporary_mesh_path": str(temporary_mesh.resolve()),
        "temporary_mesh_bytes_before_removal": 10,
        "temporary_mesh_sha256_before_removal": hashlib.sha256(
            b"validation"
        ).hexdigest(),
        "temporary_mesh_removed": True,
        "corrected_label_mesh_qc": {
            "nodes": 100,
            "tetrahedra": 200,
            "tissue_tags": [1, 2, 3, 4, 5],
            "maximum_extent_mm": 200.0,
        },
        "corrected_label_validation_role": (
            "temporary_charm_mesh_removed_not_simulated"
        ),
        "source_outputs_modified": False,
    }
    path = root / "scaffold_manifest.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    return path


def test_expected_task_matrix_is_exactly_1600(tmp_path: Path) -> None:
    profile = OperationalProfile.from_mapping(_profile(tmp_path))
    tasks = expected_task_identities(profile)
    assert len(tasks) == 1600
    assert len({(t.subject, t.target, t.condition, t.repeat) for t in tasks}) == 1600
    assert tasks[0] == SimulationTask("sub-CC110174", "left_hippocampus", "remesh", 1)
    assert tasks[-1] == SimulationTask("sub-CC720941", "right_m1", "fixed_mesh", 40)


def test_completed_campaign_validator_checks_and_collects_outputs(
    tmp_path: Path,
) -> None:
    profile = OperationalProfile.from_mapping(_profile(tmp_path))
    remesh = SimulationTask(
        profile.study_config.subjects[0], "left_hippocampus", "remesh", 1
    )
    fixed = SimulationTask(
        profile.study_config.subjects[0], "left_hippocampus", "fixed_mesh", 1
    )
    geometry = {"1": "a" * 64, "2": "b" * 64}
    _write_scaffold(profile, remesh.subject)
    cache_root = profile.cache_root / remesh.subject / remesh.target
    cache_root.mkdir(parents=True)
    pair_caches = {}
    for pair in (1, 2):
        path = cache_root / f"pair{pair}_geometry_cache.msh"
        path.write_text("cache", encoding="utf-8")
        pair_caches[str(pair)] = str(path)
    cache_manifest = cache_root / "cache_manifest.json"
    cache_manifest.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "status": "ready",
                "segmentation_policy": "reuse_approved_corrected_maps",
                "segmentation_source_version": "4.0.1",
                "subject": remesh.subject,
                "target": remesh.target,
                "source_repeat": 1,
                "pair_caches": pair_caches,
                "geometry_sha256": geometry,
                "source_geometry_sha256": geometry,
                "result_fields_removed": True,
                "pair_specific": True,
            }
        ),
        encoding="utf-8",
    )
    _write_task(profile, remesh, geometry)
    _write_task(profile, fixed, geometry, cache_manifest)

    receipt = validate_completed_campaign(
        profile,
        expected_tasks=(remesh, fixed),
    )

    assert receipt["status"] == "complete"
    assert receipt["tasks"] == 2
    assert receipt["outcome_rows"] == 6
    assert receipt["geometry_rows"] == 4
    assert receipt["fixed_caches"] == 1
    assert receipt["subject_scaffolds"] == 1
    assert receipt["qc_receipts"] == 2
    assert Path(receipt["consolidated_metrics"]).is_file()
    assert Path(receipt["consolidated_geometry"]).is_file()


def test_completed_campaign_validator_fails_on_missing_qc(tmp_path: Path) -> None:
    profile = OperationalProfile.from_mapping(_profile(tmp_path))
    task = SimulationTask(
        profile.study_config.subjects[0], "left_hippocampus", "remesh", 1
    )
    _write_scaffold(profile, task.subject)
    _write_task(profile, task, {"1": "a" * 64, "2": "b" * 64})
    (
        profile.output_root
        / task.subject
        / task.target
        / task.condition
        / task.repeat_tag
        / "_derived_qc"
        / "qc_receipt.json"
    ).unlink()

    with pytest.raises(FileNotFoundError, match="QC receipt"):
        validate_completed_campaign(profile, expected_tasks=(task,))


def test_stage_task_identities_match_exact_release_scopes(tmp_path: Path) -> None:
    profile = OperationalProfile.from_mapping(_profile(tmp_path))

    assert len(stage_task_identities(profile, "left_remesh")) == 400
    assert len(stage_task_identities(profile, "right_remesh")) == 400
    assert len(stage_task_identities(profile, "remesh_extract")) == 800
    assert len(stage_task_identities(profile, "left_fixed")) == 400
    assert len(stage_task_identities(profile, "right_fixed")) == 400
    assert len(stage_task_identities(profile, "final_extract")) == 800
    first_qc = stage_task_identities(profile, "derived_qc_0000_0799")
    second_qc = stage_task_identities(profile, "derived_qc_0800_1599")
    assert len(first_qc) == len(second_qc) == 800
    assert set(first_qc).isdisjoint(second_qc)
    assert set(first_qc) | set(second_qc) == set(expected_task_identities(profile))


def test_scaffold_stage_validation_accepts_exact_subjects_and_rejects_missing(
    tmp_path: Path,
) -> None:
    profile = OperationalProfile.from_mapping(_profile(tmp_path))
    for subject in profile.study_config.subjects:
        _write_scaffold(profile, subject)

    result = validate_stage_outputs(profile, "subject_scaffolds")

    assert result == {
        "status": "complete",
        "stage": "subject_scaffolds",
        "artifacts": 10,
    }
    missing = (
        profile.cache_root
        / "_subject_scaffolds"
        / profile.study_config.subjects[-1]
        / "scaffold_manifest.json"
    )
    missing.unlink()
    with pytest.raises(FileNotFoundError, match="scaffold"):
        validate_stage_outputs(profile, "subject_scaffolds")


def test_scaffold_stage_validation_rejects_cap_from_bootstrap_segmentation(
    tmp_path: Path,
) -> None:
    profile = OperationalProfile.from_mapping(_profile(tmp_path))
    paths = {
        subject: _write_scaffold(profile, subject)
        for subject in profile.study_config.subjects
    }
    path = paths[profile.study_config.subjects[0]]
    receipt = json.loads(path.read_text(encoding="utf-8"))
    receipt["eeg_cap_generation_label_sha256"] = "0" * 64
    path.write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(ValueError, match="scaffold contract"):
        validate_stage_outputs(profile, "subject_scaffolds")


def test_cache_validation_rejects_geometry_not_selected_from_remesh(
    tmp_path: Path,
) -> None:
    profile = OperationalProfile.from_mapping(_profile(tmp_path))
    subject = profile.study_config.subjects[0]
    target = "left_hippocampus"
    task = SimulationTask(subject, target, "remesh", 1)
    _write_scaffold(profile, subject)
    _write_task(profile, task, {"1": "a" * 64, "2": "b" * 64})
    cache_root = profile.cache_root / subject / target
    cache_root.mkdir(parents=True, exist_ok=True)
    pair_caches = {}
    for pair in (1, 2):
        path = cache_root / f"pair{pair}_geometry_cache.msh"
        path.write_text("cache", encoding="utf-8")
        pair_caches[str(pair)] = str(path)
    wrong_geometry = {"1": "c" * 64, "2": "d" * 64}
    (cache_root / "cache_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "status": "ready",
                "segmentation_policy": "reuse_approved_corrected_maps",
                "segmentation_source_version": "4.0.1",
                "subject": subject,
                "target": target,
                "source_repeat": 1,
                "pair_caches": pair_caches,
                "geometry_sha256": wrong_geometry,
                "source_geometry_sha256": wrong_geometry,
                "result_fields_removed": True,
                "pair_specific": True,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="selected remesh geometry"):
        _validate_cache(profile, subject, target)
