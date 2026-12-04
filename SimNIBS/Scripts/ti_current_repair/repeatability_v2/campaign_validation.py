"""Exact post-run validation and collection for the 1,600-run campaign."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
from typing import Iterable, Mapping

from .config import OUTCOMES
from .execution import SimulationTask
from .inventory import sha256_file
from .precision import assert_authoritative_metric_row, write_metric_table
from .profile import OperationalProfile


SHA256 = re.compile(r"^[0-9a-f]{64}$")
TABLE_BY_OUTCOME = {
    "ti_target": "ti_native_mesh_metrics.csv",
    "tdcs_pair1_matched_target": "tdcs_pair1_matched_target_metrics.csv",
    "tdcs_pair1_under_anode": "tdcs_pair1_under_anode_metrics.csv",
}


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def expected_task_identities(profile: OperationalProfile) -> tuple[SimulationTask, ...]:
    config = profile.study_config
    return tuple(
        SimulationTask(subject, target, condition, repeat)
        for subject in config.subjects
        for target in config.targets
        for condition in config.conditions
        for repeat in range(1, config.repeat_count + 1)
    )


def _cell_tasks(
    profile: OperationalProfile, *, target: str, condition: str
) -> tuple[SimulationTask, ...]:
    return tuple(
        SimulationTask(subject, target, condition, repeat)
        for subject in profile.study_config.subjects
        for repeat in range(1, profile.study_config.repeat_count + 1)
    )


def stage_task_identities(
    profile: OperationalProfile, stage: str
) -> tuple[SimulationTask, ...]:
    """Return the exact scientific tasks covered by one receipt stage."""

    blocks = {
        "left_remesh": ("left_hippocampus", "remesh"),
        "right_remesh": ("right_m1", "remesh"),
        "left_fixed": ("left_hippocampus", "fixed_mesh"),
        "right_fixed": ("right_m1", "fixed_mesh"),
    }
    if stage in blocks:
        target, condition = blocks[stage]
        return _cell_tasks(profile, target=target, condition=condition)
    if stage == "remesh_extract":
        return _cell_tasks(
            profile, target="left_hippocampus", condition="remesh"
        ) + _cell_tasks(profile, target="right_m1", condition="remesh")
    if stage == "final_extract":
        return _cell_tasks(
            profile, target="left_hippocampus", condition="fixed_mesh"
        ) + _cell_tasks(profile, target="right_m1", condition="fixed_mesh")
    if stage == "derived_qc_0000_0799":
        return stage_task_identities(profile, "remesh_extract")
    if stage == "derived_qc_0800_1599":
        return stage_task_identities(profile, "final_extract")
    raise ValueError(f"Receipt stage has no simulation-task scope: {stage}")


def _task_root(profile: OperationalProfile, task: SimulationTask) -> Path:
    return (
        profile.output_root
        / task.subject
        / task.target
        / task.condition
        / task.repeat_tag
    )


def _json_object(path: Path, label: str) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Missing or unsafe {label}: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return value


def _one_csv_row(path: Path, label: str) -> dict[str, str]:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Missing or unsafe {label}: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"{label} must contain exactly one row: {path}")
    return dict(rows[0])


def _two_csv_rows(path: Path, label: str) -> list[dict[str, str]]:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Missing or unsafe {label}: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    if len(rows) != 2:
        raise ValueError(f"{label} must contain exactly two rows: {path}")
    return rows


def _identity_matches(row: Mapping[str, object], task: SimulationTask) -> bool:
    return (
        str(row.get("subject", "")) == task.subject
        and str(row.get("target", "")) == task.target
        and str(row.get("condition", "")) == task.condition
        and int(row.get("repeat", -1)) == task.repeat
        and str(row.get("repeat_tag", "")) == task.repeat_tag
        and str(row.get("simnibs_version", "")) == "4.6.0"
    )


def _validate_cache(
    profile: OperationalProfile, subject: str, target: str
) -> tuple[Path, dict[str, object]]:
    path = profile.cache_root / subject / target / "cache_manifest.json"
    cache = _json_object(path, "fixed cache manifest")
    if (
        cache.get("schema_version") != 2
        or cache.get("status") != "ready"
        or cache.get("segmentation_policy") != "reuse_approved_corrected_maps"
        or cache.get("segmentation_source_version") != "4.0.1"
        or cache.get("subject") != subject
        or cache.get("target") != target
        or cache.get("result_fields_removed") is not True
        or cache.get("pair_specific") is not True
    ):
        raise ValueError(f"Invalid fixed cache contract: {path}")
    geometry = cache.get("geometry_sha256")
    source_geometry = cache.get("source_geometry_sha256")
    pair_caches = cache.get("pair_caches")
    if (
        not isinstance(geometry, Mapping)
        or not isinstance(source_geometry, Mapping)
        or not isinstance(pair_caches, Mapping)
        or dict(source_geometry) != dict(geometry)
    ):
        raise ValueError(f"Incomplete fixed cache contract: {path}")
    for pair in ("1", "2"):
        if SHA256.fullmatch(str(geometry.get(pair, ""))) is None:
            raise ValueError(f"Invalid fixed cache geometry hash: {path}")
        candidate = Path(str(pair_caches.get(pair, "")))
        if candidate.is_symlink():
            raise ValueError(f"Missing fixed cache pair {pair}: {candidate}")
        mesh = candidate.resolve(strict=True)
        if not mesh.is_file() or mesh.stat().st_size <= 0:
            raise ValueError(f"Missing fixed cache pair {pair}: {mesh}")
        if not mesh.is_relative_to(profile.cache_root.resolve()):
            raise ValueError(f"Fixed cache pair escapes cache root: {mesh}")
    source_repeat = int(cache.get("source_repeat", -1))
    if not 1 <= source_repeat <= profile.study_config.repeat_count:
        raise ValueError(f"Invalid fixed cache source repeat: {path}")
    source_manifest_path = (
        profile.output_root
        / subject
        / target
        / "remesh"
        / f"repeat_{source_repeat:03d}"
        / "task_manifest.json"
    )
    source_manifest = _json_object(source_manifest_path, "cache source manifest")
    if source_manifest.get("geometry_sha256") != dict(source_geometry):
        raise ValueError(
            f"Fixed cache does not match its selected remesh geometry: {path}"
        )
    return path.resolve(), cache


def _validate_scaffold(
    profile: OperationalProfile, subject: str
) -> tuple[Path, dict[str, object]]:
    path = (
        profile.cache_root / "_subject_scaffolds" / subject / "scaffold_manifest.json"
    )
    receipt = _json_object(path, "subject scaffold manifest")
    inputs = profile.subject_inputs[subject]
    expected_sources = {
        str(inputs.t1.resolve()): profile.source_image_sha256[subject]["t1"],
        str(inputs.t2.resolve()): profile.source_image_sha256[subject]["t2"],
        str(inputs.corrected_segmentation.resolve()): (
            profile.study_config.corrected_segmentation_sha256[subject]
        ),
    }
    if (
        receipt.get("schema_version") != 3
        or receipt.get("status") != "ready"
        or receipt.get("simnibs_version") != "4.6.0"
        or receipt.get("segmentation_policy") != "reuse_approved_corrected_maps"
        or receipt.get("segmentation_source_version") != "4.0.1"
        or receipt.get("subject") != subject
        or receipt.get("source_hashes") != expected_sources
        or receipt.get("generated_segmentation_authoritative") is not False
        or receipt.get("generated_segmentation_role")
        != "bootstrap_only_replaced_before_meshing"
        or Path(str(receipt.get("authoritative_meshing_label", ""))).resolve()
        != inputs.corrected_segmentation.resolve()
        or receipt.get("authoritative_meshing_label_sha256")
        != profile.study_config.corrected_segmentation_sha256[subject]
        or receipt.get("installed_corrected_label_sha256")
        != profile.study_config.corrected_segmentation_sha256[subject]
        or receipt.get("eeg_cap_generation_label_sha256")
        != profile.study_config.corrected_segmentation_sha256[subject]
        or receipt.get("eeg_cap_geometry_policy")
        != "generated_after_corrected_label_install"
        or receipt.get("temporary_mesh_removed") is not True
        or receipt.get("source_outputs_modified") is not False
        or receipt.get("corrected_label_validation_role")
        != "temporary_charm_mesh_removed_not_simulated"
    ):
        raise ValueError(f"Invalid subject scaffold contract: {path}")
    attempt = int(receipt.get("attempt", -1))
    expected_attempt_root = path.parent / "attempts" / f"attempt_{attempt:03d}"
    if (
        attempt < 1
        or Path(str(receipt.get("attempt_root", ""))).resolve()
        != expected_attempt_root.resolve()
        or not expected_attempt_root.is_dir()
        or expected_attempt_root.is_symlink()
    ):
        raise ValueError(f"Subject scaffold attempt contract differs: {path}")
    for path_key, hash_key in (
        ("installed_corrected_label", "installed_corrected_label_sha256"),
        ("eeg_cap", "eeg_cap_sha256"),
    ):
        candidate = Path(str(receipt.get(path_key, "")))
        if (
            not candidate.is_file()
            or candidate.is_symlink()
            or not candidate.resolve().is_relative_to(expected_attempt_root.resolve())
            or sha256_file(candidate) != receipt.get(hash_key)
        ):
            raise ValueError(f"Subject scaffold output changed: {candidate}")
    temporary_mesh = Path(str(receipt.get("temporary_mesh_path", "")))
    if (
        not temporary_mesh.resolve().is_relative_to(expected_attempt_root.resolve())
        or temporary_mesh.exists()
        or temporary_mesh.is_symlink()
        or int(receipt.get("temporary_mesh_bytes_before_removal", 0)) <= 0
        or SHA256.fullmatch(
            str(receipt.get("temporary_mesh_sha256_before_removal", ""))
        )
        is None
    ):
        raise ValueError(f"Subject temporary scaffold mesh contract differs: {path}")
    required = receipt.get("required_electrodes")
    if (
        not isinstance(required, list)
        or not required
        or required != sorted(set(map(str, required)))
    ):
        raise ValueError(f"Subject scaffold electrode contract differs: {path}")
    eeg_cap = Path(str(receipt["eeg_cap"]))
    with eeg_cap.open("r", encoding="utf-8", newline="") as handle:
        cap_names = {row[-1].strip() for row in csv.reader(handle) if row}
    if not set(required).issubset(cap_names):
        raise ValueError(f"Subject scaffold EEG cap lacks required electrodes: {path}")
    mesh_qc = receipt.get("corrected_label_mesh_qc")
    if (
        not isinstance(mesh_qc, Mapping)
        or int(mesh_qc.get("nodes", 0)) <= 0
        or int(mesh_qc.get("tetrahedra", 0)) <= 0
        or not {1, 2, 3}.issubset(
            {int(value) for value in mesh_qc.get("tissue_tags", [])}
        )
    ):
        raise ValueError(f"Subject corrected-label mesh QC differs: {path}")
    return path.resolve(), receipt


def _validate_qc(root: Path) -> None:
    receipt_path = root / "_derived_qc" / "qc_receipt.json"
    receipt = _json_object(receipt_path, "QC receipt")
    outputs = receipt.get("outputs")
    if (
        receipt.get("schema_version") != 2
        or receipt.get("status") != "complete"
        or receipt.get("role") != "derived_qc_only"
        or receipt.get("authoritative_metric_source") is not False
        or not isinstance(outputs, list)
        or len(outputs) != 2
    ):
        raise ValueError(f"Invalid QC receipt: {receipt_path}")
    for record in outputs:
        if not isinstance(record, Mapping):
            raise ValueError(f"Invalid QC output record: {receipt_path}")
        candidate = Path(str(record.get("path", "")))
        if candidate.is_symlink():
            raise ValueError(f"Invalid QC derivative: {candidate}")
        path = candidate.resolve(strict=True)
        if (
            not path.is_file()
            or path.stat().st_size <= 0
            or not path.is_relative_to(root.resolve())
            or record.get("dtype") != "float32"
            or record.get("role") != "derived_qc"
        ):
            raise ValueError(f"Invalid QC derivative: {path}")


def _validate_task(
    profile: OperationalProfile,
    task: SimulationTask,
    cache_contract: tuple[Path, dict[str, object]] | None,
    scaffold_contract: tuple[Path, dict[str, object]],
    seen_outputs: set[Path],
    *,
    require_metrics: bool = True,
    require_qc: bool = True,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    root = _task_root(profile, task)
    manifest_path = root / "task_manifest.json"
    manifest = _json_object(manifest_path, "task manifest")
    if (
        manifest.get("schema_version") != 2
        or manifest.get("status") != "complete"
        or manifest.get("segmentation_policy") != "reuse_approved_corrected_maps"
        or manifest.get("segmentation_source_version") != "4.0.1"
        or not _identity_matches(manifest, task)
    ):
        raise ValueError(f"Task manifest identity or status differs: {manifest_path}")
    geometry = manifest.get("geometry_sha256")
    if not isinstance(geometry, Mapping) or set(map(str, geometry)) != {"1", "2"}:
        raise ValueError(f"Task geometry contract is incomplete: {manifest_path}")
    if any(SHA256.fullmatch(str(geometry[pair])) is None for pair in ("1", "2")):
        raise ValueError(f"Task geometry hash is invalid: {manifest_path}")

    outputs = manifest.get("outputs")
    expected_outputs = 6 if task.condition == "remesh" else 3
    if not isinstance(outputs, list) or len(outputs) != expected_outputs:
        raise ValueError(f"Unexpected task output count: {manifest_path}")
    attempt = int(manifest.get("attempt", -1))
    expected_attempt_root = root / "attempts" / f"attempt_{attempt:03d}"
    if (
        attempt < 1
        or Path(str(manifest.get("attempt_root", ""))).resolve()
        != expected_attempt_root.resolve()
        or not expected_attempt_root.is_dir()
        or expected_attempt_root.is_symlink()
    ):
        raise ValueError(f"Task attempt contract is invalid: {manifest_path}")
    output_hashes: dict[Path, str] = {}
    for record in outputs:
        if not isinstance(record, Mapping):
            raise ValueError(f"Invalid task output record: {manifest_path}")
        candidate = Path(str(record.get("path", "")))
        if candidate.is_symlink():
            raise ValueError(f"Invalid task output record for {candidate}")
        path = candidate.resolve(strict=True)
        if (
            not path.is_file()
            or not path.is_relative_to(expected_attempt_root.resolve())
            or path.stat().st_size != int(record.get("size_bytes", -1))
            or SHA256.fullmatch(str(record.get("sha256", ""))) is None
        ):
            raise ValueError(f"Invalid task output record for {path}")
        if path in seen_outputs:
            raise ValueError(f"Task output is reused across repetitions: {path}")
        seen_outputs.add(path)
        output_hashes[path] = str(record["sha256"])

    component_paths_raw = manifest.get("component_field_paths")
    if not isinstance(component_paths_raw, Mapping):
        raise ValueError(
            f"Task component-field contract is incomplete: {manifest_path}"
        )
    component_paths = {
        pair: Path(str(component_paths_raw.get(pair, ""))).resolve(strict=True)
        for pair in ("1", "2")
    }
    ti_path = Path(str(manifest.get("ti_msh_path", ""))).resolve(strict=True)
    if any(path not in output_hashes for path in (*component_paths.values(), ti_path)):
        raise ValueError(
            f"Native scientific fields are absent from task outputs: {manifest_path}"
        )

    if task.condition == "remesh":
        expected_sources = {
            str(
                profile.subject_inputs[task.subject].corrected_segmentation.resolve()
            ): (profile.study_config.corrected_segmentation_sha256[task.subject]),
            str(profile.subject_inputs[task.subject].atlas.resolve()): (
                profile.study_config.atlas_sha256[task.subject]
            ),
            str(profile.targets_csv.resolve()): profile.study_config.targets_csv_sha256,
        }
        if manifest.get("source_hashes") != expected_sources:
            raise ValueError(f"Remesh source provenance differs: {manifest_path}")
        if manifest.get("electrode_placement_invoked") is False:
            raise ValueError(f"Remesh task did not place electrodes: {manifest_path}")
        geometry_paths_raw = manifest.get("component_geometry_paths")
        if not isinstance(geometry_paths_raw, Mapping):
            raise ValueError(f"Remesh geometry paths are missing: {manifest_path}")
        geometry_paths = {
            pair: Path(str(geometry_paths_raw.get(pair, ""))).resolve(strict=True)
            for pair in ("1", "2")
        }
        scaffold_path, scaffold = scaffold_contract
        head_provenance = manifest.get("head_mesh_provenance")
        if (
            not isinstance(head_provenance, Mapping)
            or head_provenance.get("meshing_backend") != "meshmesh"
            or head_provenance.get("settings_policy") != "installation_charm_ini"
            or head_provenance.get("segmentation_rerun") is not False
            or Path(str(head_provenance.get("scaffold_manifest", ""))).resolve()
            != scaffold_path
            or head_provenance.get("scaffold_manifest_sha256")
            != sha256_file(scaffold_path)
            or head_provenance.get("authoritative_meshing_label_sha256")
            != scaffold["authoritative_meshing_label_sha256"]
        ):
            raise ValueError(
                f"Remesh task did not use the fixed-label mesh contract: {manifest_path}"
            )
    else:
        if cache_contract is None:
            raise ValueError(f"Fixed task has no cache contract: {manifest_path}")
        cache_path, cache = cache_contract
        if (
            Path(str(manifest.get("cache_manifest", ""))).resolve() != cache_path
            or manifest.get("electrode_placement_invoked") is not False
            or dict(geometry) != dict(cache["geometry_sha256"])
            or int(manifest.get("source_remesh_repeat", -1))
            != int(cache["source_repeat"])
        ):
            raise ValueError(f"Fixed task geometry/provenance differs: {manifest_path}")
        geometry_paths = {
            pair: Path(str(cache["pair_caches"][pair])).resolve(strict=True)
            for pair in ("1", "2")
        }

    metric_rows: list[dict[str, str]] = []
    geometry_rows: list[dict[str, str]] = []
    if require_metrics:
        metrics_root = root / "_native_metrics"
        for outcome in OUTCOMES:
            row = _one_csv_row(
                metrics_root / TABLE_BY_OUTCOME[outcome], f"{outcome} metric table"
            )
            if not _identity_matches(row, task) or row.get("outcome_mode") != outcome:
                raise ValueError(f"Metric identity differs for {task}: {outcome}")
            assert_authoritative_metric_row(row)
            source_candidate = Path(str(row["source_msh_path"]))
            if source_candidate.is_symlink():
                raise ValueError(
                    f"Metric source is missing or unsafe: {source_candidate}"
                )
            source = source_candidate.resolve(strict=True)
            if not source.is_file():
                raise ValueError(f"Metric source is missing or unsafe: {source}")
            if row.get("source_msh_sha256") != output_hashes.get(source):
                raise ValueError(f"Metric source hash provenance differs: {source}")
            metric_rows.append(row)

        geometry_rows = _two_csv_rows(
            metrics_root / "geometry_audit.csv", "geometry audit"
        )
        observed_pairs: set[int] = set()
        for row in geometry_rows:
            if not _identity_matches(row, task):
                raise ValueError(f"Geometry row identity differs for {task}")
            pair = int(row.get("pair", -1))
            if pair not in (1, 2) or pair in observed_pairs:
                raise ValueError(f"Geometry audit pair coverage differs for {task}")
            observed_pairs.add(pair)
            if row.get("geometry_sha256") != str(geometry[str(pair)]):
                raise ValueError(f"Geometry audit hash differs for {task} pair {pair}")
            if (
                Path(str(row.get("geometry_path", ""))).resolve(strict=True)
                != geometry_paths[str(pair)]
            ):
                raise ValueError(f"Geometry audit path differs for {task} pair {pair}")
    if require_qc:
        _validate_qc(root)
    return metric_rows, geometry_rows


def validate_stage_outputs(
    profile: OperationalProfile, stage: str
) -> dict[str, object]:
    """Fail closed unless every artifact expected for one receipt stage is ready."""

    if stage == "subject_scaffolds":
        for subject in profile.study_config.subjects:
            _validate_scaffold(profile, subject)
        return {"status": "complete", "stage": stage, "artifacts": 10}
    if stage == "cache":
        cells = [
            (subject, target)
            for subject in profile.study_config.subjects
            for target in profile.study_config.targets
        ]
        for subject, target in cells:
            _validate_cache(profile, subject, target)
        return {"status": "complete", "stage": stage, "artifacts": len(cells)}
    if stage == "final_validation":
        receipt = validate_completed_campaign(profile)
        return {
            "status": "complete",
            "stage": stage,
            "artifacts": int(receipt["tasks"]),
        }

    tasks = stage_task_identities(profile, stage)
    needs_metrics = stage in {
        "remesh_extract",
        "final_extract",
        "derived_qc_0000_0799",
        "derived_qc_0800_1599",
    }
    needs_qc = stage.startswith("derived_qc_")
    fixed_cells = sorted(
        {
            (task.subject, task.target)
            for task in tasks
            if task.condition == "fixed_mesh"
        }
    )
    caches = {cell: _validate_cache(profile, *cell) for cell in fixed_cells}
    scaffolds = {
        subject: _validate_scaffold(profile, subject)
        for subject in sorted({task.subject for task in tasks})
    }
    seen_outputs: set[Path] = set()
    for task in tasks:
        _validate_task(
            profile,
            task,
            caches.get((task.subject, task.target)),
            scaffolds[task.subject],
            seen_outputs,
            require_metrics=needs_metrics,
            require_qc=needs_qc,
        )
    return {"status": "complete", "stage": stage, "artifacts": len(tasks)}


def validate_completed_campaign(
    profile: OperationalProfile,
    *,
    expected_tasks: Iterable[SimulationTask] | None = None,
) -> dict[str, object]:
    """Validate exact coverage and write consolidated native-metric tables."""

    production_scope = expected_tasks is None
    tasks = (
        tuple(expected_tasks)
        if expected_tasks is not None
        else expected_task_identities(profile)
    )
    identities = {
        (task.subject, task.target, task.condition, task.repeat) for task in tasks
    }
    if len(identities) != len(tasks):
        raise ValueError("Expected campaign task identities contain duplicates")
    if production_scope and len(tasks) != profile.study_config.expected_simulations:
        raise ValueError("Production validation task scope is not exactly 1,600")

    fixed_cells = sorted(
        {
            (task.subject, task.target)
            for task in tasks
            if task.condition == "fixed_mesh"
        }
    )
    caches = {cell: _validate_cache(profile, *cell) for cell in fixed_cells}
    scaffolds = {
        subject: _validate_scaffold(profile, subject)
        for subject in sorted({task.subject for task in tasks})
    }
    seen_outputs: set[Path] = set()
    metrics: list[dict[str, str]] = []
    geometry: list[dict[str, str]] = []
    for task in tasks:
        task_metrics, task_geometry = _validate_task(
            profile,
            task,
            caches.get((task.subject, task.target)),
            scaffolds[task.subject],
            seen_outputs,
        )
        metrics.extend(task_metrics)
        geometry.extend(task_geometry)

    for (subject, target), (_, cache) in caches.items():
        source_repeat = int(cache["source_repeat"])
        source_manifest_path = (
            profile.output_root
            / subject
            / target
            / "remesh"
            / f"repeat_{source_repeat:03d}"
            / "task_manifest.json"
        )
        source_manifest = _json_object(source_manifest_path, "cache source manifest")
        if source_manifest.get("geometry_sha256") != cache.get(
            "source_geometry_sha256"
        ):
            raise ValueError(
                f"Fixed cache does not match its selected remesh geometry: {source_manifest_path}"
            )

    expected_outcomes = len(tasks) * len(OUTCOMES)
    expected_geometry = len(tasks) * 2
    if len(metrics) != expected_outcomes or len(geometry) != expected_geometry:
        raise ValueError("Collected campaign row counts differ from exact scope")
    validation_root = profile.output_root / "_campaign_validation"
    metrics_path = validation_root / "native_metrics.csv"
    geometry_path = validation_root / "geometry_audit.csv"
    write_metric_table(metrics_path, metrics)
    write_metric_table(geometry_path, geometry)
    receipt: dict[str, object] = {
        "schema_version": 2,
        "status": "complete",
        "mode": "full_production" if production_scope else "test_scope",
        "simnibs_version": profile.study_config.simnibs_version,
        "segmentation_policy": profile.study_config.segmentation_policy,
        "segmentation_source_version": (
            profile.study_config.segmentation_source_version
        ),
        "tasks": len(tasks),
        "outcome_rows": len(metrics),
        "geometry_rows": len(geometry),
        "fixed_caches": len(caches),
        "subject_scaffolds": len(scaffolds),
        "qc_receipts": len(tasks),
        "consolidated_metrics": str(metrics_path.resolve()),
        "consolidated_geometry": str(geometry_path.resolve()),
        "source_outputs_modified": False,
        "large_output_hashes_recomputed": False,
        "large_output_integrity": "existence_size_and_recorded_sha256_format",
    }
    _atomic_json(validation_root / "final_validation.json", receipt)
    return receipt
