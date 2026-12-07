"""Fail-closed production operations for the exact SimNIBS 3.2.6 fixed arm."""

from __future__ import annotations

from copy import deepcopy
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Callable, Mapping

import numpy as np

from .campaign import current_code_commit
from .config import CANONICAL_SUBJECTS, TARGETS
from .extraction import TABLE_BY_OUTCOME
from .inventory import sha256_file
from .precision import read_metric_table, require_float64, write_metric_table
from .production_controller import (
    ControllerContract,
    WaveJob,
    WaveSpec,
    advance_controller,
    attach_missing_controller,
    attach_wave_controller,
    initialize_submission_receipt,
    read_submission_receipt,
    release_wave_with_controller,
    resume_campaign_submission,
    retry_failed_controller,
    submit_wave,
)
from .simnibs_adapter import SimNIBS326Adapter, grossman_max_ti
from .v3_audit import (
    probe_existing_mesh_solver,
    run_v3_fixed_replacement_task,
    v3_fixed_task_identity,
)
from .v3_fixed_campaign import (
    SHA256,
    SEGMENTATION_POLICY,
    SEGMENTATION_SOURCE_VERSION,
    SIMNIBS_MODULE,
    SIMNIBS_VERSION,
    SOURCE_BACKEND,
    build_v3_fixed_stage_plan,
    build_v3_fixed_wave_plan,
    build_v3_source_inventory,
    extract_v3_fixed_task,
    prepare_v3_fixed_caches,
    select_v3_cache_sources,
    validate_v3_fixed_records,
    validate_v3_source_selection,
)
from .v3_fixed_profile import V3FixedProfile, load_v3_fixed_profile


METRIC_FLOAT_FIELDS = (
    "roi_mean_v_per_m",
    "roi_median_v_per_m",
    "roi_p95_v_per_m",
    "achieved_roi_volume_mm3",
    "finite_volume_mm3",
    "finite_volume_fraction",
)


def _json_object(path: Path, label: str) -> dict[str, object]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Missing or unsafe {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Unreadable {label}: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object: {path}")
    return payload


def _normalise_metric_row(raw: Mapping[str, object]) -> dict[str, object]:
    row = dict(raw)
    row["repeat"] = int(row["repeat"])
    if "schema_version" in row:
        row["schema_version"] = int(row["schema_version"])
    if "preliminary" in row:
        row["preliminary"] = str(row["preliminary"]).casefold() == "true"
    return row


def _normalise_geometry_row(raw: Mapping[str, object]) -> dict[str, object]:
    row = dict(raw)
    row["repeat"] = int(row["repeat"])
    row["pair"] = int(row["pair"])
    row["preliminary"] = str(row["preliminary"]).casefold() == "true"
    return row


def _bound_receipt_table(
    *,
    receipt_root: Path,
    record: object,
    expected_path: Path,
    expected_rows: int,
    label: str,
) -> Path:
    if not isinstance(record, Mapping):
        raise ValueError(f"Selection receipt lacks {label}")
    relative = Path(str(record.get("path", "")))
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError(f"Selection receipt has an unsafe {label} path")
    candidate = receipt_root / relative
    if candidate.is_symlink() or not candidate.is_file():
        raise FileNotFoundError(f"Missing or unsafe {label}: {candidate}")
    resolved = candidate.resolve(strict=True)
    if (
        resolved != expected_path.resolve(strict=True)
        or not resolved.is_relative_to(receipt_root.resolve(strict=True))
        or int(record.get("rows", -1)) != expected_rows
        or SHA256.fullmatch(str(record.get("sha256", ""))) is None
        or sha256_file(resolved) != record.get("sha256")
    ):
        raise ValueError(f"Selection receipt binding differs for {label}")
    return resolved


def load_v3_source_tables(
    profile: V3FixedProfile,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Load the hash-bound historical selection and geometry tables."""

    dataset_receipt = profile.dataset_root / "_consolidation" / "complete.json"
    if (
        dataset_receipt.is_symlink()
        or not dataset_receipt.is_file()
        or sha256_file(dataset_receipt)
        != profile.dataset_completion_receipt_sha256
    ):
        raise ValueError("Consolidated dataset completion receipt hash differs")
    if (
        profile.selection_receipt.is_symlink()
        or not profile.selection_receipt.is_file()
        or sha256_file(profile.selection_receipt) != profile.selection_receipt_sha256
    ):
        raise ValueError("Historical selection receipt hash differs")
    receipt = _json_object(profile.selection_receipt, "historical selection receipt")
    if (
        receipt.get("status") != "complete"
        or receipt.get("workflow") != "historical_component_analysis_collection"
        or receipt.get("version") != "simnibs326"
        or receipt.get("analysis_version") != "simnibs326"
        or receipt.get("simnibs_version") != SIMNIBS_VERSION
        or receipt.get("preliminary") is not True
        or receipt.get("source_outputs_modified") is not False
    ):
        raise ValueError("Historical selection receipt identity differs")
    receipt_root = profile.selection_receipt.parent
    tables = receipt.get("tables")
    if not isinstance(tables, Mapping):
        raise ValueError("Historical selection receipt lacks metric tables")
    metrics: list[dict[str, object]] = []
    for target in TARGETS:
        key = f"{target}/remesh/ti_target"
        table = _bound_receipt_table(
            receipt_root=receipt_root,
            record=tables.get(key),
            expected_path=profile.selection_tables[target],
            expected_rows=400,
            label=key,
        )
        metrics.extend(
            _normalise_metric_row(row)
            for row in read_metric_table(
                table,
                float_fields=METRIC_FLOAT_FIELDS,
                float_precision="round_trip",
            )
        )
    geometry_table = _bound_receipt_table(
        receipt_root=receipt_root,
        record=receipt.get("geometry_audit"),
        expected_path=profile.geometry_audit_table,
        expected_rows=3200,
        label="geometry_audit",
    )
    all_geometry = [
        _normalise_geometry_row(row)
        for row in read_metric_table(
            geometry_table, float_fields=(), float_precision="round_trip"
        )
    ]
    geometry = [row for row in all_geometry if row.get("condition") == "remesh"]
    if len(metrics) != 800 or len(geometry) != 1600:
        raise ValueError("Historical v3 remesh selection scope differs")
    return metrics, geometry


def load_v3_source_inventory(profile: V3FixedProfile) -> dict[str, object]:
    metrics, geometry = load_v3_source_tables(profile)
    return build_v3_source_inventory(
        metrics, geometry, dataset_root=profile.dataset_root
    )


def _profile_table_from_receipt(
    *,
    receipt_root: Path,
    record: object,
    expected_rows: int,
    label: str,
) -> Path:
    if not isinstance(record, Mapping):
        raise ValueError(f"Selection receipt lacks {label}")
    relative = Path(str(record.get("path", "")))
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError(f"Selection receipt has an unsafe {label} path")
    candidate = receipt_root / relative
    if (
        candidate.is_symlink()
        or not candidate.is_file()
        or int(record.get("rows", -1)) != expected_rows
        or SHA256.fullmatch(str(record.get("sha256", ""))) is None
        or sha256_file(candidate) != record.get("sha256")
    ):
        raise ValueError(f"Selection receipt binding differs for {label}")
    return candidate.resolve(strict=True)


def build_v3_fixed_profile_file(
    *,
    dataset_root: Path,
    selection_receipt: Path,
    atlas_root: Path,
    cache_root: Path,
    output_root: Path,
    campaign_root: Path,
    log_root: Path,
    profile_output: Path,
) -> dict[str, object]:
    """Create and fully audit one immutable v3 fixed operational profile."""

    dataset = dataset_root.expanduser()
    if dataset.is_symlink() or not dataset.is_dir():
        raise ValueError(f"Dataset root is missing or unsafe: {dataset}")
    dataset = dataset.resolve(strict=True)
    completion = dataset / "_consolidation" / "complete.json"
    if completion.is_symlink() or not completion.is_file():
        raise FileNotFoundError(f"Missing dataset completion receipt: {completion}")
    receipt_path = selection_receipt.expanduser()
    receipt = _json_object(receipt_path, "historical selection receipt")
    if (
        receipt.get("status") != "complete"
        or receipt.get("workflow") != "historical_component_analysis_collection"
        or receipt.get("version") != "simnibs326"
        or receipt.get("analysis_version") != "simnibs326"
        or receipt.get("simnibs_version") != SIMNIBS_VERSION
        or receipt.get("preliminary") is not True
        or receipt.get("source_outputs_modified") is not False
    ):
        raise ValueError("Historical selection receipt identity differs")
    receipt_path = receipt_path.resolve(strict=True)
    tables = receipt.get("tables")
    if not isinstance(tables, Mapping):
        raise ValueError("Historical selection receipt lacks metric tables")
    selection_tables = {
        target: _profile_table_from_receipt(
            receipt_root=receipt_path.parent,
            record=tables.get(f"{target}/remesh/ti_target"),
            expected_rows=400,
            label=f"{target}/remesh/ti_target",
        )
        for target in TARGETS
    }
    geometry = _profile_table_from_receipt(
        receipt_root=receipt_path.parent,
        record=receipt.get("geometry_audit"),
        expected_rows=3200,
        label="geometry_audit",
    )
    atlases = atlas_root.expanduser()
    if atlases.is_symlink() or not atlases.is_dir():
        raise ValueError(f"Atlas root is missing or unsafe: {atlases}")
    atlas_paths: dict[str, Path] = {}
    atlas_hashes: dict[str, str] = {}
    for subject in CANONICAL_SUBJECTS:
        candidate = atlases / f"{subject}.nii.gz"
        if not candidate.is_file():
            candidate = atlases / f"{subject}.nii"
        if candidate.is_symlink() or not candidate.is_file():
            raise FileNotFoundError(f"Missing or unsafe atlas for {subject}: {candidate}")
        resolved = candidate.resolve(strict=True)
        atlas_paths[subject] = resolved
        atlas_hashes[subject] = sha256_file(resolved)
    payload: dict[str, object] = {
        "schema_version": 1,
        "workflow": "simnibs326_exact_fixed_geometry_v1",
        "simnibs_version": SIMNIBS_VERSION,
        "simnibs_module": SIMNIBS_MODULE,
        "source_backend": SOURCE_BACKEND,
        "subjects": list(CANONICAL_SUBJECTS),
        "targets": list(TARGETS),
        "repeat_count": 40,
        "dataset_root": str(dataset),
        "dataset_completion_receipt_sha256": sha256_file(completion),
        "selection_receipt": str(receipt_path),
        "selection_receipt_sha256": sha256_file(receipt_path),
        "selection_tables": {
            target: str(path) for target, path in selection_tables.items()
        },
        "geometry_audit_table": str(geometry),
        "atlas_paths": {
            subject: str(path) for subject, path in atlas_paths.items()
        },
        "atlas_sha256": atlas_hashes,
        "cache_root": str(cache_root.expanduser().resolve(strict=False)),
        "output_root": str(output_root.expanduser().resolve(strict=False)),
        "campaign_root": str(campaign_root.expanduser().resolve(strict=False)),
        "log_root": str(log_root.expanduser().resolve(strict=False)),
    }
    profile = V3FixedProfile.from_mapping(payload)
    destination = profile_output.expanduser().resolve(strict=False)
    production_roots = (
        profile.cache_root,
        profile.output_root,
        profile.campaign_root,
        profile.log_root,
    )
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"V3 profile output already exists: {destination}")
    if any(
        destination == root or destination.is_relative_to(root)
        for root in production_roots
    ):
        raise ValueError("V3 profile output must remain outside production roots")
    inventory = load_v3_source_inventory(profile)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(destination, payload)
    return {
        "schema_version": 1,
        "status": "ready",
        "profile": str(destination),
        "profile_sha256": sha256_file(destination),
        "source_inventory": {
            key: inventory[key]
            for key in ("ti_meshes", "component_meshes", "source_manifests")
        },
        "fixed_simulations": profile.expected_simulations,
        "component_solves": profile.expected_component_solves,
        "production_roots_created": False,
    }


def _selected_source_for_cell(
    profile: V3FixedProfile,
    *,
    subject: str,
    target: str,
) -> dict[str, object]:
    metrics, geometry = load_v3_source_tables(profile)
    selected = select_v3_cache_sources(metrics)
    matches = [
        row
        for row in selected
        if row["subject"] == subject and row["target"] == target
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one selected v3 source for {subject} {target}")
    ready = validate_v3_source_selection(
        matches[0], dataset_root=profile.dataset_root
    )
    repeat = int(ready["repeat"])
    selected_geometry = [
        row
        for row in geometry
        if row["subject"] == subject
        and row["target"] == target
        and int(row["repeat"]) == repeat
    ]
    if {int(row["pair"]) for row in selected_geometry} != {1, 2}:
        raise ValueError("Selected v3 source lacks both geometry-audit rows")
    manifest_path = Path(str(ready["source_task_manifest"]))
    for row in selected_geometry:
        pair = str(int(row["pair"]))
        component = Path(str(ready["component_geometry_paths"][pair]))
        if (
            Path(str(row["source_msh_path"])).resolve(strict=True) != component
            or sha256_file(component) != row["source_msh_sha256"]
            or Path(str(row["task_manifest"])).resolve(strict=True) != manifest_path
            or sha256_file(manifest_path) != row["task_manifest_sha256"]
        ):
            raise ValueError("Selected v3 component geometry binding differs")
    return ready


def prepare_v3_cache_task(
    profile: V3FixedProfile,
    task_index: int,
    *,
    adapter: object | None = None,
    allow_invalid_cache_recovery: bool = False,
) -> dict[str, object]:
    if not 0 <= task_index < 20:
        raise IndexError(f"V3 cache task index outside 0..19: {task_index}")
    target_index, subject_index = divmod(task_index, len(CANONICAL_SUBJECTS))
    subject = CANONICAL_SUBJECTS[subject_index]
    target = TARGETS[target_index]
    selected = _selected_source_for_cell(
        profile, subject=subject, target=target
    )
    caches = prepare_v3_fixed_caches(
        [selected],
        cache_root=profile.cache_root,
        adapter=adapter or SimNIBS326Adapter(),
        allow_invalid_cache_recovery=allow_invalid_cache_recovery,
    )
    if len(caches) != 1:
        raise AssertionError("One v3 cache task must create exactly one cache")
    return caches[0]


def _cache_manifest_path(profile: V3FixedProfile, subject: str, target: str) -> Path:
    return profile.cache_root / subject / target / "cache_manifest.json"


def _task_root(profile: V3FixedProfile, task: object) -> Path:
    return (
        profile.output_root
        / task.subject
        / task.target
        / task.condition
        / task.repeat_tag
    )


def _load_cache_records(
    profile: V3FixedProfile, *, adapter: object | None = None
) -> list[dict[str, object]]:
    implementation = adapter or SimNIBS326Adapter()
    return [
        _validate_v3_cache_index(profile, index, adapter=implementation)
        for index in range(20)
    ]


def _load_task_records(
    profile: V3FixedProfile,
    *,
    cache_records: Mapping[tuple[str, str], Mapping[str, object]] | None = None,
) -> tuple[list[dict[str, object]], dict[Path, str]]:
    records: list[dict[str, object]] = []
    output_hashes: dict[Path, str] = {}
    seen_outputs: set[Path] = set()
    for task_index in range(800):
        manifest = _validate_v3_fixed_index(
            profile, task_index, cache_records=cache_records
        )
        outputs = manifest["outputs"]
        for output in outputs:
            resolved = Path(str(output["path"])).resolve(strict=True)
            if resolved in seen_outputs:
                raise ValueError(f"Duplicate v3 fixed output path: {resolved}")
            seen_outputs.add(resolved)
            output_hashes[resolved] = str(output["sha256"])
        records.append(manifest)
    return records, output_hashes


def _geometry_rows_from_tasks(
    tasks: list[dict[str, object]],
) -> list[dict[str, object]]:
    return [
        {
            "subject": task["subject"],
            "target": task["target"],
            "condition": task["condition"],
            "repeat": task["repeat"],
            "pair": pair,
            "geometry_sha256": task["geometry_sha256"][str(pair)],
        }
        for task in tasks
        for pair in (1, 2)
    ]


def _load_native_rows(
    profile: V3FixedProfile,
    tasks: list[dict[str, object]],
    output_hashes: Mapping[Path, str],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    metrics: list[dict[str, object]] = []
    geometry: list[dict[str, object]] = []
    by_identity = {
        (str(task["subject"]), str(task["target"]), int(task["repeat"])): task
        for task in tasks
    }
    for task_index in range(800):
        task_identity = v3_fixed_task_identity(task_index)
        identity = (
            task_identity.subject,
            task_identity.target,
            task_identity.repeat,
        )
        task = by_identity[identity]
        root = _task_root(profile, task_identity) / "_native_metrics"
        for outcome, filename in TABLE_BY_OUTCOME.items():
            rows = read_metric_table(
                root / filename,
                float_fields=METRIC_FLOAT_FIELDS,
                float_precision="round_trip",
            )
            if len(rows) != 1:
                raise ValueError(f"Expected one v3 native metric row: {root / filename}")
            row = _normalise_metric_row(rows[0])
            source = Path(str(row["source_msh_path"]))
            if (
                row.get("subject") != task_identity.subject
                or row.get("target") != task_identity.target
                or row.get("condition") != "fixed_mesh"
                or int(row["repeat"]) != task_identity.repeat
                or row.get("outcome_mode") != outcome
                or source.is_symlink()
                or not source.is_file()
                or output_hashes.get(source.resolve(strict=True))
                != row.get("source_msh_sha256")
            ):
                raise ValueError(f"V3 native metric provenance differs: {root / filename}")
            metrics.append(row)
        geometry_rows = read_metric_table(
            root / "geometry_audit.csv",
            float_fields=(),
            float_precision="round_trip",
        )
        if len(geometry_rows) != 2:
            raise ValueError(f"Expected two v3 geometry rows: {root}")
        for raw in geometry_rows:
            row = dict(raw)
            row["repeat"] = int(row["repeat"])
            row["pair"] = int(row["pair"])
            if (
                row.get("subject") != task_identity.subject
                or row.get("target") != task_identity.target
                or row.get("condition") != "fixed_mesh"
                or row["repeat"] != task_identity.repeat
                or row["geometry_sha256"]
                != task["geometry_sha256"][str(row["pair"])]
                or str(row.get("electrode_placement_invoked", "")).casefold()
                != "false"
            ):
                raise ValueError(f"V3 native geometry provenance differs: {root}")
            geometry.append(row)
    return metrics, geometry


def validate_v3_stage_outputs(
    profile: V3FixedProfile, stage: str
) -> dict[str, object]:
    if stage == "cache_preparation":
        caches = _load_cache_records(profile)
        return {"status": "complete", "stage": stage, "artifacts": len(caches)}
    if stage == "fixed_simulation":
        caches = _load_cache_records(profile)
        cache_by_cell = {
            (str(record["subject"]), str(record["target"])): record
            for record in caches
        }
        tasks, _ = _load_task_records(profile, cache_records=cache_by_cell)
        validate_v3_fixed_records(caches, tasks, _geometry_rows_from_tasks(tasks))
        return {"status": "complete", "stage": stage, "artifacts": len(tasks)}
    if stage in {"native_extraction", "final_validation"}:
        receipt = validate_v3_completed_campaign(profile)
        return {
            "status": "complete",
            "stage": stage,
            "artifacts": int(receipt["tasks"]),
        }
    raise ValueError(f"Unknown v3 fixed validation stage: {stage}")


def _atomic_json(path: Path, payload: Mapping[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _validate_existing_v3_final_receipt(
    profile: V3FixedProfile,
) -> dict[str, object]:
    validation_root = profile.campaign_root / "_campaign_validation"
    receipt_path = validation_root / "final_validation.json"
    receipt = _json_object(receipt_path, "v3 final validation receipt")
    if (
        receipt.get("status") != "complete"
        or receipt.get("workflow") != "simnibs326_exact_fixed_geometry_v1"
        or receipt.get("simnibs_version") != SIMNIBS_VERSION
        or receipt.get("fixed_caches") != 20
        or receipt.get("tasks") != 800
        or receipt.get("component_fields") != 1600
        or receipt.get("ti_fields") != 800
        or receipt.get("geometry_rows") != 1600
        or receipt.get("electrode_placement_events") != 0
        or receipt.get("metric_rows") != 2400
        or receipt.get("source_outputs_modified") is not False
    ):
        raise ValueError(f"Existing v3 final validation receipt differs: {receipt_path}")
    tables = receipt.get("tables")
    expected_rows = {
        **{filename: 800 for filename in TABLE_BY_OUTCOME.values()},
        "geometry_audit.csv": 1600,
    }
    if not isinstance(tables, Mapping) or set(tables) != set(expected_rows):
        raise ValueError(f"Existing v3 final table scope differs: {receipt_path}")
    for filename, rows in expected_rows.items():
        record = tables[filename]
        if not isinstance(record, Mapping):
            raise ValueError(f"Existing v3 final table record differs: {filename}")
        relative = Path(str(record.get("path", "")))
        candidate = validation_root / relative
        if (
            relative != Path(filename)
            or candidate.is_symlink()
            or not candidate.is_file()
            or int(record.get("rows", -1)) != rows
            or SHA256.fullmatch(str(record.get("sha256", ""))) is None
            or sha256_file(candidate) != record.get("sha256")
        ):
            raise ValueError(f"Existing v3 final table changed: {candidate}")
    return receipt


def validate_v3_completed_campaign(profile: V3FixedProfile) -> dict[str, object]:
    validation_root = profile.campaign_root / "_campaign_validation"
    receipt_path = validation_root / "final_validation.json"
    existing_receipt: dict[str, object] | None = None
    if receipt_path.is_file() and not receipt_path.is_symlink():
        existing_receipt = _validate_existing_v3_final_receipt(profile)
    elif validation_root.exists() or validation_root.is_symlink():
        raise ValueError(f"Refusing incomplete v3 validation root: {validation_root}")
    caches = _load_cache_records(profile)
    cache_by_cell = {
        (str(record["subject"]), str(record["target"])): record
        for record in caches
    }
    tasks, output_hashes = _load_task_records(
        profile, cache_records=cache_by_cell
    )
    metrics, geometry = _load_native_rows(profile, tasks, output_hashes)
    scope = validate_v3_fixed_records(caches, tasks, geometry)
    if len(metrics) != 2400:
        raise ValueError("V3 final validation requires exactly 2,400 metric rows")
    if existing_receipt is not None:
        return existing_receipt
    staging = validation_root.with_name(
        f".{validation_root.name}.tmp-{os.getpid()}"
    )
    if staging.exists() or staging.is_symlink():
        raise ValueError(f"V3 validation staging path exists: {staging}")
    staging.mkdir(parents=True)
    try:
        tables: dict[str, dict[str, object]] = {}
        for outcome, filename in TABLE_BY_OUTCOME.items():
            rows = [row for row in metrics if row["outcome_mode"] == outcome]
            if len(rows) != 800:
                raise ValueError(f"V3 final table {outcome} lacks 800 rows")
            path = staging / filename
            write_metric_table(path, rows)
            tables[filename] = {
                "path": filename,
                "rows": len(rows),
                "sha256": sha256_file(path),
            }
        geometry_path = staging / "geometry_audit.csv"
        write_metric_table(geometry_path, geometry)
        tables[geometry_path.name] = {
            "path": geometry_path.name,
            "rows": len(geometry),
            "sha256": sha256_file(geometry_path),
        }
        receipt = {
            "schema_version": 1,
            "status": "complete",
            "workflow": "simnibs326_exact_fixed_geometry_v1",
            "simnibs_version": SIMNIBS_VERSION,
            **scope,
            "metric_rows": len(metrics),
            "tables": tables,
            "source_outputs_modified": False,
        }
        _atomic_json(staging / "final_validation.json", receipt)
        validation_root.parent.mkdir(parents=True, exist_ok=True)
        staging.replace(validation_root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return receipt


def run_v3_stage(
    profile: V3FixedProfile,
    stage: str,
    task_index: int,
    *,
    allow_invalid_recovery: bool = False,
) -> dict[str, object]:
    if stage == "cache_preparation":
        return prepare_v3_cache_task(
            profile,
            task_index,
            allow_invalid_cache_recovery=allow_invalid_recovery,
        )
    if stage == "fixed_simulation":
        return run_v3_fixed_replacement_task(
            task_index=task_index,
            cache_root=profile.cache_root,
            output_root=profile.output_root,
            allow_invalid_manifest_recovery=allow_invalid_recovery,
        )
    if stage == "native_extraction":
        return extract_v3_fixed_task(profile, task_index)
    if stage == "final_validation":
        if task_index != 0:
            raise IndexError("V3 final-validation task index must be 0")
        return validate_v3_completed_campaign(profile)
    raise ValueError(f"Unknown v3 fixed stage: {stage}")


def _nearest_existing_parent(path: Path) -> Path:
    candidate = path.resolve(strict=False)
    while not candidate.exists():
        if candidate.parent == candidate:
            raise ValueError(f"No existing parent for storage probe: {path}")
        candidate = candidate.parent
    if candidate.is_symlink() or not candidate.is_dir():
        raise ValueError(f"Unsafe storage-probe parent: {candidate}")
    return candidate


def probe_v3_fixed_runtime(
    *,
    profile_path: Path,
    evidence_output: Path,
    required_storage_bytes: int,
    adapter_factory: Callable[[], SimNIBS326Adapter] = SimNIBS326Adapter,
) -> dict[str, object]:
    """Probe v3 APIs and one native round trip without running FEM."""

    if required_storage_bytes <= 0:
        raise ValueError("required_storage_bytes must be positive")
    resolved_profile = profile_path.expanduser().resolve(strict=True)
    profile = load_v3_fixed_profile(resolved_profile)
    inventory = load_v3_source_inventory(profile)
    adapter = adapter_factory()
    version = str(getattr(__import__("simnibs"), "__version__", "unknown"))
    if version != SIMNIBS_VERSION:
        raise ValueError(f"Expected SimNIBS {SIMNIBS_VERSION}, observed {version}")
    solver = probe_existing_mesh_solver(adapter.fem)
    calc_parameters = set(inspect.signature(adapter.fem.calc_fields).parameters)
    if not {"potential", "potentials"}.intersection(calc_parameters) or not {
        "fields",
        "field",
    }.intersection(calc_parameters) or "cond" not in calc_parameters:
        raise ValueError("SimNIBS v3 calc_fields signature is incompatible")
    selection = inventory["selections"][0]
    source = Path(str(selection["component_geometry_paths"]["1"]))
    metadata = adapter.solver_metadata(
        source,
        pair=1,
        stimulation=selection["stimulation"],
    )
    if (
        metadata.get("pair") != 1
        or metadata.get("electrode_placement_invoked") is not False
        or not metadata.get("conductivity_by_tag")
        or metadata.get("electrode_surface_tags") != [2101, 2102]
    ):
        raise ValueError("SimNIBS v3 source-mesh solver metadata probe differs")
    source_mesh = adapter.mesh_io.read_msh(str(source))
    source_e = require_float64(source_mesh.field["E"].value, "v3 native E field")
    with tempfile.TemporaryDirectory(prefix="repv3-runtime-") as temporary:
        round_trip = Path(temporary) / "round_trip.msh"
        adapter.mesh_io.write_msh(deepcopy(source_mesh), str(round_trip))
        reread = adapter.mesh_io.read_msh(str(round_trip))
        reread_e = require_float64(reread.field["E"].value, "round-trip v3 E field")
        if not np.array_equal(source_e, reread_e):
            raise ValueError("SimNIBS v3 native float64 field round trip differs")
        if adapter.geometry_sha256(source) != adapter.geometry_sha256(round_trip):
            raise ValueError("SimNIBS v3 native geometry round trip differs")
    fixture = grossman_max_ti(
        np.asarray([[1.0, 0.0, 0.0]], dtype=np.float64),
        np.asarray([[0.5, 0.0, 0.0]], dtype=np.float64),
    )
    if not np.array_equal(fixture, np.asarray([1.0], dtype=np.float64)):
        raise ValueError("Grossman maximum-envelope fixture differs")
    storage_parent = _nearest_existing_parent(profile.output_root)
    available = shutil.disk_usage(storage_parent).free
    if available < required_storage_bytes:
        raise ValueError(
            f"Insufficient storage: {available} < {required_storage_bytes} bytes"
        )
    result = {
        "schema_version": 1,
        "status": "ready",
        "workflow": "simnibs326_exact_fixed_geometry_v1_runtime_probe",
        "operational_profile": str(resolved_profile),
        "operational_profile_sha256": sha256_file(resolved_profile),
        "code_commit": current_code_commit(),
        "simnibs_module": SIMNIBS_MODULE,
        "simnibs_version": version,
        "existing_mesh_solver": solver,
        "source_mesh_metadata_probe": {
            "pair": 1,
            "conductivity_tags": len(metadata["conductivity_by_tag"]),
            "electrode_surface_tags": metadata["electrode_surface_tags"],
            "electrode_placement_invoked": False,
        },
        "native_float64_round_trip": True,
        "maximum_envelope_fixture": True,
        "production_solve_invoked": False,
        "source_inventory": {
            key: inventory[key]
            for key in ("ti_meshes", "component_meshes", "source_manifests")
        },
        "required_storage_bytes": required_storage_bytes,
        "available_storage_bytes": available,
        "storage_probe_parent": str(storage_parent),
    }
    if evidence_output.exists() or evidence_output.is_symlink():
        raise ValueError(f"Runtime evidence output already exists: {evidence_output}")
    evidence_output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(evidence_output, result)
    return result


def preflight_v3_fixed_campaign(
    *,
    profile_path: Path,
    evidence_path: Path,
    worker_script: Path,
    controller_script: Path,
) -> dict[str, object]:
    """Validate complete production scope without creating roots or jobs."""

    resolved_profile = profile_path.expanduser().resolve(strict=True)
    profile = load_v3_fixed_profile(resolved_profile)
    evidence = _json_object(evidence_path, "v3 runtime evidence")
    if (
        evidence.get("status") != "ready"
        or evidence.get("workflow")
        != "simnibs326_exact_fixed_geometry_v1_runtime_probe"
        or Path(str(evidence.get("operational_profile", ""))).resolve()
        != resolved_profile
        or evidence.get("operational_profile_sha256")
        != sha256_file(resolved_profile)
        or evidence.get("code_commit") != current_code_commit()
        or evidence.get("simnibs_module") != SIMNIBS_MODULE
        or evidence.get("simnibs_version") != SIMNIBS_VERSION
        or not isinstance(evidence.get("existing_mesh_solver"), Mapping)
        or evidence["existing_mesh_solver"].get("status") != "ready"
        or not isinstance(evidence.get("source_mesh_metadata_probe"), Mapping)
        or evidence["source_mesh_metadata_probe"].get(
            "electrode_placement_invoked"
        )
        is not False
        or evidence["source_mesh_metadata_probe"].get("electrode_surface_tags")
        != [2101, 2102]
        or int(evidence["source_mesh_metadata_probe"].get("conductivity_tags", 0))
        <= 0
        or evidence.get("native_float64_round_trip") is not True
        or evidence.get("maximum_envelope_fixture") is not True
        or evidence.get("production_solve_invoked") is not False
        or int(evidence.get("available_storage_bytes", -1))
        < int(evidence.get("required_storage_bytes", 0))
        or int(evidence.get("required_storage_bytes", 0)) <= 0
    ):
        raise ValueError("V3 runtime evidence is incomplete or stale")
    for path, label in (
        (worker_script, "v3 worker script"),
        (controller_script, "v3 controller script"),
    ):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Missing or unsafe {label}: {path}")
        if not os.access(path, os.X_OK):
            raise ValueError(f"V3 launcher is not executable: {path}")
    inventory = load_v3_source_inventory(profile)
    source_counts = {
        key: inventory[key]
        for key in ("ti_meshes", "component_meshes", "source_manifests")
    }
    if evidence.get("source_inventory") != source_counts:
        raise ValueError("V3 runtime evidence source inventory is stale")
    for subject in CANONICAL_SUBJECTS:
        atlas = profile.atlas_paths[subject]
        if (
            atlas.is_symlink()
            or not atlas.is_file()
            or sha256_file(atlas) != profile.atlas_sha256[subject]
        ):
            raise ValueError(f"V3 atlas hash or path differs for {subject}: {atlas}")
    for root, label in (
        (profile.cache_root, "cache_root"),
        (profile.output_root, "output_root"),
        (profile.campaign_root, "campaign_root"),
        (profile.log_root, "log_root"),
    ):
        if root.exists() or root.is_symlink():
            raise ValueError(f"V3 {label} must remain new before submission: {root}")
    return {
        "schema_version": 1,
        "status": "ready",
        "workflow": "simnibs326_exact_fixed_geometry_v1_preflight",
        "profile": str(resolved_profile),
        "profile_sha256": sha256_file(resolved_profile),
        "code_commit": current_code_commit(),
        "simnibs_module": SIMNIBS_MODULE,
        "simnibs_version": SIMNIBS_VERSION,
        "subjects": 10,
        "targets": 2,
        "repeats": 40,
        "cache_tasks": 20,
        "fixed_simulations": 800,
        "component_solves": 1600,
        "fixed_array": "0-799%50",
        "reduced_scope": False,
        "electrode_placement_invoked": False,
        "source_inventory": source_counts,
        "submission_receipt_exists": False,
    }


V3_CONTROLLER_CONTRACT = ControllerContract(
    simnibs_module=SIMNIBS_MODULE,
    expected_version=SIMNIBS_VERSION,
    environment_prefix="V3_FIXED",
    job_name_prefix="repv3-fixed",
)


def _v3_sbatch_options(
    log_root: Path, *, allow_invalid_recovery: bool = False
) -> dict[str, object]:
    extra_exports = {
        "V3_FIXED_LOG_ROOT": str(log_root.resolve()),
        "V3_FIXED_PIPELINE_DIR": str(Path(__file__).resolve().parents[2]),
        "SIMNIBS_MODULE": SIMNIBS_MODULE,
        "EXPECTED_SIMNIBS_VERSION": SIMNIBS_VERSION,
    }
    if allow_invalid_recovery:
        extra_exports["V3_FIXED_ALLOW_INVALID_RECOVERY"] = "1"
    return {
        "environment_prefix": "V3_FIXED",
        "job_name_prefix": "repv3-fixed",
        "extra_exports": extra_exports,
    }


def release_v3_wave(
    *,
    wave: object,
    receipt_path: Path,
    profile_path: Path,
    worker_script: Path,
    controller_script: Path,
    log_root: Path,
    python_bin: str,
    command_runner: Callable[..., object] | None = None,
) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if command_runner is not None:
        kwargs["command_runner"] = command_runner
    return release_wave_with_controller(
        wave=wave,
        receipt_path=receipt_path,
        profile_path=profile_path,
        worker_script=worker_script,
        controller_script=controller_script,
        log_root=log_root,
        simnibs_module=SIMNIBS_MODULE,
        python_bin=python_bin,
        stage_plan=build_v3_fixed_stage_plan(),
        sbatch_options=_v3_sbatch_options(log_root),
        contract=V3_CONTROLLER_CONTRACT,
        **kwargs,
    )


def initial_v3_submission(
    *,
    receipt_path: Path,
    profile_path: Path,
    worker_script: Path,
    controller_script: Path,
    log_root: Path,
    python_bin: str,
) -> dict[str, object]:
    log_root.mkdir(parents=True, exist_ok=True)
    initialize_submission_receipt(receipt_path)
    return release_v3_wave(
        wave=build_v3_fixed_wave_plan()[0],
        receipt_path=receipt_path,
        profile_path=profile_path,
        worker_script=worker_script,
        controller_script=controller_script,
        log_root=log_root,
        python_bin=python_bin,
    )


def resume_v3_submission(
    *,
    receipt_path: Path,
    profile_path: Path,
    worker_script: Path,
    controller_script: Path,
    log_root: Path,
    python_bin: str,
) -> dict[str, object]:
    waves = build_v3_fixed_wave_plan()
    return resume_campaign_submission(
        receipt_path=receipt_path,
        wave_plan=waves,
        attach_controller=lambda _wave: attach_missing_controller(
            receipt_path=receipt_path,
            profile_path=profile_path,
            controller_script=controller_script,
            log_root=log_root,
            simnibs_module=SIMNIBS_MODULE,
            python_bin=python_bin,
            worker_script=worker_script,
            wave_plan=waves,
            contract=V3_CONTROLLER_CONTRACT,
        ),
        release_wave=lambda wave: release_v3_wave(
            wave=wave,
            receipt_path=receipt_path,
            profile_path=profile_path,
            worker_script=worker_script,
            controller_script=controller_script,
            log_root=log_root,
            python_bin=python_bin,
        ),
    )


def retry_v3_controller(
    *,
    receipt_path: Path,
    profile_path: Path,
    worker_script: Path,
    controller_script: Path,
    log_root: Path,
    python_bin: str,
    completed_wave_key: str,
    failed_controller_job_id: str,
) -> dict[str, str]:
    return retry_failed_controller(
        receipt_path=receipt_path,
        profile_path=profile_path,
        controller_script=controller_script,
        log_root=log_root,
        simnibs_module=SIMNIBS_MODULE,
        python_bin=python_bin,
        completed_wave_key=completed_wave_key,
        failed_controller_job_id=failed_controller_job_id,
        worker_script=worker_script,
        wave_plan=build_v3_fixed_wave_plan(),
        contract=V3_CONTROLLER_CONTRACT,
    )


def advance_v3_controller(
    *,
    profile: V3FixedProfile,
    completed_wave_key: str,
    receipt_path: Path,
    profile_path: Path,
    worker_script: Path,
    controller_script: Path,
    log_root: Path,
    python_bin: str,
) -> dict[str, object]:
    return advance_controller(
        profile=profile,
        completed_wave_key=completed_wave_key,
        receipt_path=receipt_path,
        wave_plan=build_v3_fixed_wave_plan(),
        validate_stage=validate_v3_stage_outputs,
        release_wave=lambda wave: release_v3_wave(
            wave=wave,
            receipt_path=receipt_path,
            profile_path=profile_path,
            worker_script=worker_script,
            controller_script=controller_script,
            log_root=log_root,
            python_bin=python_bin,
        ),
    )


def _validate_v3_cache_index(
    profile: V3FixedProfile,
    task_index: int,
    *,
    adapter: object | None = None,
) -> dict[str, object]:
    if not 0 <= task_index < 20:
        raise IndexError(f"V3 cache task index outside 0..19: {task_index}")
    target_index, subject_index = divmod(task_index, len(CANONICAL_SUBJECTS))
    subject = CANONICAL_SUBJECTS[subject_index]
    target = TARGETS[target_index]
    path = _cache_manifest_path(profile, subject, target)
    record = _json_object(path, "v3 fixed cache manifest")
    pair_caches = record.get("pair_caches")
    hashes = record.get("geometry_sha256")
    if (
        record.get("schema_version") != 2
        or record.get("status") != "ready"
        or record.get("subject") != subject
        or record.get("target") != target
        or record.get("segmentation_policy") != SEGMENTATION_POLICY
        or record.get("segmentation_source_version")
        != SEGMENTATION_SOURCE_VERSION
        or record.get("source_backend") != SOURCE_BACKEND
        or not 1 <= int(record.get("source_repeat", -1)) <= 40
        or record.get("result_fields_removed") is not True
        or record.get("pair_specific") is not True
        or not isinstance(pair_caches, Mapping)
        or not isinstance(hashes, Mapping)
        or set(map(str, pair_caches)) != {"1", "2"}
        or set(map(str, hashes)) != {"1", "2"}
    ):
        raise ValueError(f"V3 fixed cache identity differs: {path}")
    implementation = adapter or SimNIBS326Adapter()
    for pair in ("1", "2"):
        candidate = Path(str(pair_caches[pair]))
        if (
            candidate.is_symlink()
            or not candidate.is_file()
            or not candidate.resolve(strict=True).is_relative_to(
                path.parent.resolve(strict=True)
            )
            or implementation.geometry_sha256(candidate) != hashes[pair]
        ):
            raise ValueError(f"V3 fixed cache geometry changed: {candidate}")
    return record


def _validate_v3_fixed_index(
    profile: V3FixedProfile,
    task_index: int,
    *,
    cache_records: Mapping[tuple[str, str], Mapping[str, object]] | None = None,
) -> dict[str, object]:
    task = v3_fixed_task_identity(task_index)
    cache_index = TARGETS.index(task.target) * len(CANONICAL_SUBJECTS) + CANONICAL_SUBJECTS.index(
        task.subject
    )
    cache = (
        cache_records[(task.subject, task.target)]
        if cache_records is not None
        else _validate_v3_cache_index(profile, cache_index)
    )
    root = _task_root(profile, task)
    manifest_path = root / "task_manifest.json"
    manifest = _json_object(manifest_path, "v3 fixed task manifest")
    expected_identity = {
        "status": "complete",
        "simnibs_version": SIMNIBS_VERSION,
        "subject": task.subject,
        "target": task.target,
        "condition": "fixed_mesh",
        "repeat": task.repeat,
        "repeat_tag": task.repeat_tag,
        "electrode_placement_invoked": False,
    }
    if any(manifest.get(key) != value for key, value in expected_identity.items()):
        raise ValueError(f"V3 fixed task identity differs: {manifest_path}")
    if (
        manifest.get("geometry_sha256") != cache.get("geometry_sha256")
        or Path(str(manifest.get("cache_manifest", ""))).resolve(strict=True)
        != _cache_manifest_path(profile, task.subject, task.target).resolve(strict=True)
    ):
        raise ValueError(f"V3 fixed task cache binding differs: {manifest_path}")
    attempt = int(manifest.get("attempt", -1))
    attempt_root = root / "attempts" / f"attempt_{attempt:03d}"
    if (
        attempt < 1
        or Path(str(manifest.get("attempt_root", ""))).resolve()
        != attempt_root.resolve()
    ):
        raise ValueError(f"V3 fixed task attempt differs: {manifest_path}")
    components = manifest.get("component_field_paths")
    if not isinstance(components, Mapping) or set(map(str, components)) != {"1", "2"}:
        raise ValueError(f"V3 fixed task component paths differ: {manifest_path}")
    expected_paths = {
        Path(str(components[pair])).resolve(strict=True) for pair in ("1", "2")
    }
    expected_paths.add(Path(str(manifest.get("ti_msh_path", ""))).resolve(strict=True))
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or len(outputs) != 3:
        raise ValueError(f"V3 fixed task outputs differ: {manifest_path}")
    observed_paths: set[Path] = set()
    for output in outputs:
        if not isinstance(output, Mapping):
            raise ValueError(f"V3 fixed task output differs: {manifest_path}")
        candidate = Path(str(output.get("path", "")))
        if candidate.is_symlink() or not candidate.is_file():
            raise ValueError(f"Missing or unsafe v3 fixed output: {candidate}")
        resolved = candidate.resolve(strict=True)
        if (
            not resolved.is_relative_to(attempt_root.resolve(strict=True))
            or resolved.stat().st_size != int(output.get("size_bytes", -1))
            or sha256_file(resolved) != output.get("sha256")
        ):
            raise ValueError(f"V3 fixed output changed: {candidate}")
        observed_paths.add(resolved)
    if observed_paths != expected_paths:
        raise ValueError(f"V3 fixed output path set differs: {manifest_path}")
    return manifest


def _validate_v3_extraction_index(
    profile: V3FixedProfile,
    task_index: int,
    *,
    cache_records: Mapping[tuple[str, str], Mapping[str, object]] | None = None,
) -> dict[str, object]:
    manifest = _validate_v3_fixed_index(
        profile, task_index, cache_records=cache_records
    )
    task = v3_fixed_task_identity(task_index)
    output_hashes = {
        Path(str(record["path"])).resolve(strict=True): str(record["sha256"])
        for record in manifest["outputs"]
    }
    root = _task_root(profile, task) / "_native_metrics"
    for outcome, filename in TABLE_BY_OUTCOME.items():
        rows = read_metric_table(
            root / filename,
            float_fields=METRIC_FLOAT_FIELDS,
            float_precision="round_trip",
        )
        if len(rows) != 1:
            raise ValueError(f"V3 native extraction row count differs: {root / filename}")
        row = _normalise_metric_row(rows[0])
        source = Path(str(row.get("source_msh_path", "")))
        if (
            row.get("subject") != task.subject
            or row.get("target") != task.target
            or row.get("condition") != "fixed_mesh"
            or row.get("repeat") != task.repeat
            or row.get("outcome_mode") != outcome
            or source.is_symlink()
            or not source.is_file()
            or output_hashes.get(source.resolve(strict=True))
            != row.get("source_msh_sha256")
        ):
            raise ValueError(f"V3 native extraction provenance differs: {root / filename}")
    geometry = read_metric_table(
        root / "geometry_audit.csv",
        float_fields=(),
        float_precision="round_trip",
    )
    if len(geometry) != 2 or {int(row["pair"]) for row in geometry} != {1, 2}:
        raise ValueError(f"V3 native extraction geometry differs: {root}")
    for row in geometry:
        pair = str(int(row["pair"]))
        if (
            row.get("subject") != task.subject
            or row.get("target") != task.target
            or row.get("condition") != "fixed_mesh"
            or int(row["repeat"]) != task.repeat
            or row.get("geometry_sha256") != manifest["geometry_sha256"][pair]
            or str(row.get("electrode_placement_invoked", "")).casefold()
            != "false"
        ):
            raise ValueError(f"V3 native extraction geometry provenance differs: {root}")
    return {
        "status": "complete",
        "subject": task.subject,
        "target": task.target,
        "repeat": task.repeat,
    }


def audit_v3_stage_indices(
    profile: V3FixedProfile, stage: str
) -> dict[str, object]:
    """Return exact absent or invalid indices without mutating campaign state."""

    cache_records: dict[tuple[str, str], Mapping[str, object]] | None = None
    if stage in {"fixed_simulation", "native_extraction"}:
        adapter = SimNIBS326Adapter()
        validated = [
            _validate_v3_cache_index(profile, index, adapter=adapter)
            for index in range(20)
        ]
        cache_records = {
            (str(record["subject"]), str(record["target"])): record
            for record in validated
        }
    validators: dict[str, tuple[int, Callable[[V3FixedProfile, int], object]]] = {
        "cache_preparation": (20, _validate_v3_cache_index),
        "fixed_simulation": (
            800,
            lambda selected, index: _validate_v3_fixed_index(
                selected, index, cache_records=cache_records
            ),
        ),
        "native_extraction": (
            800,
            lambda selected, index: _validate_v3_extraction_index(
                selected, index, cache_records=cache_records
            ),
        ),
        "final_validation": (
            1,
            lambda selected, _index: _validate_existing_v3_final_receipt(selected),
        ),
    }
    if stage not in validators:
        raise ValueError(f"Unknown v3 recovery stage: {stage}")
    count, validator = validators[stage]
    invalid: list[int] = []
    reasons: dict[str, str] = {}
    for index in range(count):
        try:
            validator(profile, index)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
            invalid.append(index)
            reasons[str(index)] = f"{type(error).__name__}: {error}"
    return {
        "schema_version": 1,
        "status": "incomplete" if invalid else "complete",
        "stage": stage,
        "task_count": count,
        "invalid_indices": invalid,
        "reasons": reasons,
    }


def _latest_controller_job_id(
    rows: Mapping[str, object], wave_key: str
) -> str:
    patterns = (
        re.compile(rf"^controller_after_{re.escape(wave_key)}$"),
        re.compile(rf"^controller_retry_[0-9]{{3}}_after_{re.escape(wave_key)}$"),
        re.compile(rf"^controller_recovery_[0-9]{{3}}_after_{re.escape(wave_key)}$"),
    )
    matches = [
        row.job_id
        for key, row in rows.items()
        if any(pattern.fullmatch(key) for pattern in patterns)
    ]
    if not matches:
        raise ValueError(f"No controller is recorded for wave {wave_key}")
    return matches[-1]


def _v3_recovery_wave(
    *,
    stage: str,
    attempt: int,
    indices: tuple[int, ...],
    stages: Mapping[str, object],
    canonical_wave: WaveSpec,
) -> WaveSpec:
    recovery_key = f"{stage}_recovery_{attempt:03d}"
    spec = stages[stage]
    jobs = [
        WaveJob(
            receipt_key=recovery_key,
            worker_stage=stage,
            array_start=min(indices),
            array_end=max(indices),
            concurrency=spec.concurrency,
            cpus=spec.cpus,
            memory_gb=spec.memory_gb,
            walltime=spec.walltime,
            array_indices=indices,
        )
    ]
    if stage == "native_extraction":
        final_spec = stages["final_validation"]
        jobs.append(
            WaveJob(
                receipt_key=f"final_validation_recovery_{attempt:03d}",
                worker_stage="final_validation",
                array_start=0,
                array_end=0,
                concurrency=final_spec.concurrency,
                cpus=final_spec.cpus,
                memory_gb=final_spec.memory_gb,
                walltime=final_spec.walltime,
                depends_on=(recovery_key,),
            )
        )
    return WaveSpec(
        key=canonical_wave.key,
        validation_keys=canonical_wave.validation_keys,
        jobs=tuple(jobs),
        attach_controller=canonical_wave.attach_controller,
    )


def recover_v3_stage(
    *,
    profile: V3FixedProfile,
    stage: str,
    failed_controller_job_id: str | None,
    receipt_path: Path,
    profile_path: Path,
    worker_script: Path,
    controller_script: Path,
    log_root: Path,
    python_bin: str,
    audit_function: Callable[[V3FixedProfile, str], dict[str, object]] = audit_v3_stage_indices,
    command_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, object]:
    """Submit only audit-proven invalid indices under new append-only keys."""

    stages = {item.name: item for item in build_v3_fixed_stage_plan()}
    waves = build_v3_fixed_wave_plan()
    wave_by_stage = {
        job.worker_stage: wave for wave in waves for job in wave.jobs
    }
    if stage not in stages or stage not in wave_by_stage:
        raise ValueError(f"Unknown v3 recovery stage: {stage}")
    rows = read_submission_receipt(receipt_path)
    if stage not in rows:
        raise ValueError(f"Original v3 stage is not recorded: {stage}")
    canonical_wave = wave_by_stage[stage]
    if canonical_wave.attach_controller:
        if failed_controller_job_id is None:
            raise ValueError("A failed controller job ID is required for this recovery")
        latest = _latest_controller_job_id(rows, canonical_wave.key)
        if latest != failed_controller_job_id:
            raise ValueError(
                "Failed controller job ID does not match the latest recorded "
                f"controller: {failed_controller_job_id!r} != {latest!r}"
            )
    attempts = [
        int(match.group(1))
        for key in rows
        if (
            match := re.fullmatch(
                rf"{re.escape(stage)}_recovery_([0-9]{{3}})", key
            )
        )
    ]
    if attempts:
        latest_attempt = max(attempts)
        recovery_key = f"{stage}_recovery_{latest_attempt:03d}"
        if recovery_key in rows:
            audit_path = receipt_path.with_name(f"{recovery_key}.audit.json")
            previous_audit = _json_object(audit_path, "v3 recovery audit")
            raw_indices = previous_audit.get("invalid_indices")
            if not isinstance(raw_indices, list):
                raise ValueError("V3 recovery audit lacks invalid_indices")
            indices = tuple(int(value) for value in raw_indices)
            if (
                not indices
                or indices != tuple(sorted(set(indices)))
                or previous_audit.get("stage") != stage
                or previous_audit.get("recovery_key") != recovery_key
                or previous_audit.get("worker_job_id")
                not in (None, rows[recovery_key].job_id)
            ):
                raise ValueError("Recorded v3 recovery audit binding differs")
            if previous_audit.get("worker_job_id") is None:
                previous_audit = {
                    **previous_audit,
                    "worker_job_id": rows[recovery_key].job_id,
                }
                _atomic_json(audit_path, previous_audit)
            recovery_wave = _v3_recovery_wave(
                stage=stage,
                attempt=latest_attempt,
                indices=indices,
                stages=stages,
                canonical_wave=canonical_wave,
            )
            if canonical_wave.attach_controller:
                controller_key = (
                    f"controller_recovery_{latest_attempt:03d}_after_"
                    f"{canonical_wave.key}"
                )
                if controller_key not in rows:
                    controller = attach_wave_controller(
                        wave=recovery_wave,
                        receipt_path=receipt_path,
                        profile_path=profile_path,
                        controller_script=controller_script,
                        log_root=log_root,
                        simnibs_module=SIMNIBS_MODULE,
                        python_bin=python_bin,
                        worker_script=worker_script,
                        controller_receipt_key=controller_key,
                        command_runner=command_runner,
                        contract=V3_CONTROLLER_CONTRACT,
                    )
                    return {
                        "status": "recovery_controller_attached",
                        "stage": stage,
                        "invalid_indices": list(indices),
                        "recovery_key": recovery_key,
                        "jobs": {recovery_key: rows[recovery_key].job_id},
                        "controller": controller,
                        "audit_receipt": str(audit_path),
                    }
            elif any(job.receipt_key not in rows for job in recovery_wave.jobs):
                accepted = submit_wave(
                    wave=recovery_wave,
                    receipt_path=receipt_path,
                    profile=profile_path,
                    worker_script=worker_script,
                    log_root=log_root,
                    command_runner=command_runner,
                    stage_plan=build_v3_fixed_stage_plan(),
                    sbatch_options=_v3_sbatch_options(
                        log_root, allow_invalid_recovery=True
                    ),
                )
                _atomic_json(
                    audit_path,
                    {
                        **previous_audit,
                        "worker_job_id": accepted[recovery_key],
                    },
                )
                return {
                    "status": "recovery_wave_resumed",
                    "stage": stage,
                    "invalid_indices": list(indices),
                    "recovery_key": recovery_key,
                    "jobs": accepted,
                    "controller": None,
                    "audit_receipt": str(audit_path),
                }
    audit = audit_function(profile, stage)
    raw_indices = audit.get("invalid_indices")
    if not isinstance(raw_indices, list):
        raise ValueError("V3 recovery audit lacks invalid_indices")
    indices = tuple(int(value) for value in raw_indices)
    if not indices:
        raise ValueError(
            f"V3 stage {stage} has no invalid indices; no recovery is permitted"
        )
    if indices != tuple(sorted(set(indices))):
        raise ValueError("V3 recovery indices must be unique and sorted")
    attempt = max(attempts, default=0) + 1
    recovery_key = f"{stage}_recovery_{attempt:03d}"
    recovery_wave = _v3_recovery_wave(
        stage=stage,
        attempt=attempt,
        indices=indices,
        stages=stages,
        canonical_wave=canonical_wave,
    )
    log_root.mkdir(parents=True, exist_ok=True)
    audit_path = receipt_path.with_name(f"{recovery_key}.audit.json")
    _atomic_json(
        audit_path,
        {
            **audit,
            "recovery_key": recovery_key,
            "worker_job_id": None,
        },
    )
    accepted = submit_wave(
        wave=recovery_wave,
        receipt_path=receipt_path,
        profile=profile_path,
        worker_script=worker_script,
        log_root=log_root,
        command_runner=command_runner,
        stage_plan=build_v3_fixed_stage_plan(),
        sbatch_options=_v3_sbatch_options(
            log_root, allow_invalid_recovery=True
        ),
    )
    _atomic_json(
        audit_path,
        {
            **audit,
            "recovery_key": recovery_key,
            "worker_job_id": accepted[recovery_key],
        },
    )
    controller: dict[str, str] | None = None
    if canonical_wave.attach_controller:
        controller = attach_wave_controller(
            wave=recovery_wave,
            receipt_path=receipt_path,
            profile_path=profile_path,
            controller_script=controller_script,
            log_root=log_root,
            simnibs_module=SIMNIBS_MODULE,
            python_bin=python_bin,
            worker_script=worker_script,
            controller_receipt_key=(
                f"controller_recovery_{attempt:03d}_after_{canonical_wave.key}"
            ),
            command_runner=command_runner,
            contract=V3_CONTROLLER_CONTRACT,
        )
    return {
        "status": "recovery_submitted",
        "stage": stage,
        "invalid_indices": list(indices),
        "recovery_key": recovery_key,
        "jobs": accepted,
        "controller": controller,
        "audit_receipt": str(audit_path),
    }
