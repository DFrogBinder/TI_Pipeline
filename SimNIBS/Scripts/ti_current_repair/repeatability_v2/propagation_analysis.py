"""Native extraction and paired analysis for existing CHARM mesh propagation."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
from typing import Iterable, Mapping, Sequence

import numpy as np

from .config import OUTCOMES
from .extraction import TABLE_BY_OUTCOME
from .historical import METRIC_FLOAT_FIELDS, validate_collection_receipt
from .inventory import sha256_file
from .native_pipeline import extract_task_manifest
from .precision import read_metric_table, write_metric_table
from .propagation_campaign import PropagationTask, read_propagation_tasks
from .propagation_config import PropagationConfig


PROPAGATION_CONDITION = "uncorrected_segmentation_mesh"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _read_json(path: Path, label: str) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Missing or unsafe {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Unreadable {label}: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object: {path}")
    return payload


def _finite_metric(row: Mapping[str, object], metric: str) -> float:
    try:
        value = float(row[metric])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Missing numeric metric {metric}") from error
    if not math.isfinite(value):
        raise ValueError(f"Non-finite metric {metric}")
    return value


def build_paired_comparison(
    *,
    new_rows: Iterable[Mapping[str, object]],
    corrected_rows: Iterable[Mapping[str, object]],
    subjects: Sequence[str],
    targets: Sequence[str],
    outcomes: Sequence[str],
    metric: str,
    corrected_repeats: int,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Compare one uncorrected result with 40 corrected remeshes per cell.

    Bootstrap resampling is performed across paired participants only. The
    corrected technical repeats are summarized within their participant cell.
    """

    if corrected_repeats < 2 or bootstrap_draws < 1:
        raise ValueError("corrected_repeats and bootstrap_draws are invalid")
    subject_tuple = tuple(subjects)
    target_tuple = tuple(targets)
    outcome_tuple = tuple(outcomes)
    expected_keys = {
        (subject, target, outcome)
        for subject in subject_tuple
        for target in target_tuple
        for outcome in outcome_tuple
    }
    new_by_key: dict[tuple[str, str, str], list[Mapping[str, object]]] = defaultdict(list)
    corrected_by_key: dict[
        tuple[str, str, str], list[Mapping[str, object]]
    ] = defaultdict(list)
    for row in new_rows:
        if str(row.get("condition")) != PROPAGATION_CONDITION:
            continue
        key = (
            str(row.get("subject")),
            str(row.get("target")),
            str(row.get("outcome_mode")),
        )
        new_by_key[key].append(row)
    for row in corrected_rows:
        if str(row.get("condition")) != "remesh":
            continue
        key = (
            str(row.get("subject")),
            str(row.get("target")),
            str(row.get("outcome_mode")),
        )
        corrected_by_key[key].append(row)
    if set(new_by_key) != expected_keys:
        raise ValueError("Uncorrected result cells differ from configured scope")
    if set(corrected_by_key) != expected_keys:
        raise ValueError("Corrected remesh cells differ from configured scope")

    paired: list[dict[str, object]] = []
    for subject in subject_tuple:
        for target in target_tuple:
            for outcome in outcome_tuple:
                key = (subject, target, outcome)
                new_cell = new_by_key[key]
                if len(new_cell) != 1:
                    raise ValueError(
                        f"Expected exactly one uncorrected result for {key}; "
                        f"observed {len(new_cell)}"
                    )
                corrected_cell = corrected_by_key[key]
                if len(corrected_cell) != corrected_repeats:
                    raise ValueError(
                        f"Expected exactly {corrected_repeats} corrected remesh runs "
                        f"for {key}; observed {len(corrected_cell)}"
                    )
                repeat_ids = [int(row["repeat"]) for row in corrected_cell]
                if sorted(repeat_ids) != list(range(1, corrected_repeats + 1)):
                    raise ValueError(f"Corrected remesh repeat IDs differ for {key}")
                corrected_values = np.asarray(
                    [_finite_metric(row, metric) for row in corrected_cell],
                    dtype=np.float64,
                )
                new_value = _finite_metric(new_cell[0], metric)
                corrected_mean = float(np.mean(corrected_values, dtype=np.float64))
                corrected_median = float(np.median(corrected_values))
                corrected_sd = float(np.std(corrected_values, ddof=1, dtype=np.float64))
                corrected_min = float(np.min(corrected_values))
                corrected_max = float(np.max(corrected_values))
                difference = new_value - corrected_mean
                percent_difference = (
                    100.0 * difference / corrected_mean
                    if corrected_mean != 0.0
                    else ""
                )
                percentile = 100.0 * (
                    float(np.sum(corrected_values < new_value))
                    + 0.5 * float(np.sum(corrected_values == new_value))
                ) / corrected_repeats
                paired.append(
                    {
                        "subject": subject,
                        "target": target,
                        "outcome_mode": outcome,
                        "metric": metric,
                        "uncorrected_condition": PROPAGATION_CONDITION,
                        "corrected_condition": "remesh",
                        "uncorrected_value_v_per_m": new_value,
                        "corrected_repeats": corrected_repeats,
                        "corrected_mean_v_per_m": corrected_mean,
                        "corrected_median_v_per_m": corrected_median,
                        "corrected_sd_v_per_m": corrected_sd,
                        "corrected_cv_percent": (
                            100.0 * corrected_sd / abs(corrected_mean)
                            if corrected_mean != 0.0
                            else ""
                        ),
                        "corrected_min_v_per_m": corrected_min,
                        "corrected_max_v_per_m": corrected_max,
                        "paired_difference_v_per_m": difference,
                        "paired_percent_difference": percent_difference,
                        "standardized_difference_vs_corrected_sd": (
                            difference / corrected_sd if corrected_sd > 0.0 else ""
                        ),
                        "empirical_percentile_within_corrected_remesh": percentile,
                        "outside_corrected_remesh_range": (
                            new_value < corrected_min or new_value > corrected_max
                        ),
                        "interpretation": (
                            "paired_uncorrected_vs_corrected_segmentation_mesh_sensitivity"
                        ),
                        "independent_segmentation_repeatability": False,
                    }
                )

    rng = np.random.default_rng(bootstrap_seed)
    summaries: list[dict[str, object]] = []
    for target in target_tuple:
        for outcome in outcome_tuple:
            rows = [
                row
                for row in paired
                if row["target"] == target and row["outcome_mode"] == outcome
            ]
            if [str(row["subject"]) for row in rows] != list(subject_tuple):
                raise ValueError(f"Paired participant order differs for {(target, outcome)}")
            differences = np.asarray(
                [float(row["paired_difference_v_per_m"]) for row in rows],
                dtype=np.float64,
            )
            percentages = np.asarray(
                [float(row["paired_percent_difference"]) for row in rows],
                dtype=np.float64,
            )
            indices = rng.integers(
                0, len(subject_tuple), size=(bootstrap_draws, len(subject_tuple))
            )
            boot_difference = np.mean(differences[indices], axis=1, dtype=np.float64)
            boot_percentage = np.mean(percentages[indices], axis=1, dtype=np.float64)
            summaries.append(
                {
                    "target": target,
                    "outcome_mode": outcome,
                    "metric": metric,
                    "participants": len(subject_tuple),
                    "technical_repeats_per_participant": corrected_repeats,
                    "participant_is_resampling_unit": True,
                    "mean_paired_difference_v_per_m": float(np.mean(differences)),
                    "median_paired_difference_v_per_m": float(
                        np.median(differences)
                    ),
                    "sd_paired_difference_v_per_m": float(
                        np.std(differences, ddof=1)
                    ),
                    "min_paired_difference_v_per_m": float(np.min(differences)),
                    "max_paired_difference_v_per_m": float(np.max(differences)),
                    "mean_paired_percent_difference": float(np.mean(percentages)),
                    "median_paired_percent_difference": float(
                        np.median(percentages)
                    ),
                    "bootstrap_draws": bootstrap_draws,
                    "bootstrap_seed": bootstrap_seed,
                    "mean_difference_bootstrap_ci_low_v_per_m": float(
                        np.percentile(boot_difference, 2.5)
                    ),
                    "mean_difference_bootstrap_ci_high_v_per_m": float(
                        np.percentile(boot_difference, 97.5)
                    ),
                    "mean_percent_difference_bootstrap_ci_low": float(
                        np.percentile(boot_percentage, 2.5)
                    ),
                    "mean_percent_difference_bootstrap_ci_high": float(
                        np.percentile(boot_percentage, 97.5)
                    ),
                    "exploratory_simnibs_401": True,
                    "independent_segmentation_repeatability": False,
                }
            )
    return paired, summaries


def _task(config: PropagationConfig, task_index: int) -> PropagationTask:
    tasks = read_propagation_tasks(config.output.task_manifest)
    if len(tasks) != config.execution.expected_simulations:
        raise ValueError("Propagation task manifest scope differs")
    if task_index < 0 or task_index >= len(tasks):
        raise IndexError(f"Propagation task index outside 0..{len(tasks) - 1}")
    return tasks[task_index]


def extract_propagation_task(
    config: PropagationConfig, task_index: int
) -> dict[str, object]:
    task = _task(config, task_index)
    manifest_path = task.task_root / "task_manifest.json"
    manifest = _read_json(manifest_path, "propagation simulation manifest")
    expected_identity = {
        "status": "complete",
        "subject": task.subject_id,
        "target": task.target,
        "condition": PROPAGATION_CONDITION,
        "repeat": 1,
        "repeat_tag": task.realization_id,
        "simnibs_version": config.software.expected_version,
        "source_head_mesh_sha256": task.mesh_sha256,
    }
    for key, expected in expected_identity.items():
        if manifest.get(key) != expected:
            raise ValueError(
                f"Propagation simulation manifest {key} differs for task {task_index}"
            )
    for record in manifest.get("outputs", []):
        path = Path(str(record["path"]))
        if not path.is_file() or sha256_file(path) != record.get("sha256"):
            raise ValueError(f"Propagation simulation output differs: {path}")
    destination = task.task_root / "_native_metrics"
    receipt_path = destination / "extraction_receipt.json"
    if receipt_path.is_file():
        receipt = _read_json(receipt_path, "propagation extraction receipt")
        if (
            receipt.get("status") == "complete"
            and receipt.get("simulation_manifest_sha256")
            == sha256_file(manifest_path)
        ):
            tables = receipt.get("tables")
            if isinstance(tables, dict) and len(tables) == 4 and all(
                isinstance(record, dict)
                and Path(str(record.get("path", ""))).is_file()
                and sha256_file(Path(str(record["path"])))
                == record.get("sha256")
                for record in tables.values()
            ):
                return receipt
        raise ValueError(f"Stale propagation extraction receipt: {receipt_path}")
    result = extract_task_manifest(
        manifest_path=manifest_path,
        atlas_path=task.atlas_path,
        output_root=destination,
    )
    tables = {
        name: {
            "path": path,
            "sha256": sha256_file(Path(path)),
        }
        for name, path in dict(result["tables"]).items()
    }
    receipt: dict[str, object] = {
        **result,
        "workflow": "uncorrected_charm_propagation_extraction",
        "task_id": task.task_id,
        "subject": task.subject_id,
        "target": task.target,
        "simulation_manifest_sha256": sha256_file(manifest_path),
        "atlas_sha256": task.atlas_sha256,
        "tables": tables,
    }
    _write_json(receipt_path, receipt)
    return receipt


def _table_record(
    path: Path, rows: int, *, relative_to: Path | None = None
) -> dict[str, object]:
    recorded = path.relative_to(relative_to) if relative_to is not None else path
    return {"path": str(recorded), "rows": rows, "sha256": sha256_file(path)}


def _validate_propagation_collection(
    config: PropagationConfig,
) -> dict[str, object]:
    root = config.output.root / "collected"
    receipt = _read_json(root / "collection_receipt.json", "propagation collection receipt")
    expected_rows = len(config.subjects)
    if (
        receipt.get("status") != "complete"
        or receipt.get("config_sha256") != config.sha256
        or receipt.get("source_simulations") != config.execution.expected_simulations
        or receipt.get("outcome_rows") != config.execution.expected_simulations * 3
        or receipt.get("geometry_rows") != config.execution.expected_simulations * 2
    ):
        raise ValueError("Propagation collection receipt scope differs")
    tables = receipt.get("tables")
    expected_keys = {
        f"{target.name}/{outcome}"
        for target in config.targets
        for outcome in OUTCOMES
    }
    if not isinstance(tables, dict) or set(tables) != expected_keys:
        raise ValueError("Propagation collection table scope differs")
    records = [*tables.values(), receipt.get("geometry_audit")]
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Propagation collection table receipt is invalid")
        relative = Path(str(record.get("path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Propagation collection table path is unsafe")
        path = root / relative
        expected = (
            config.execution.expected_simulations * 2
            if relative.name == "geometry_audit.csv"
            else expected_rows
        )
        if (
            record.get("rows") != expected
            or not path.is_file()
            or path.is_symlink()
            or sha256_file(path) != record.get("sha256")
        ):
            raise ValueError(f"Propagation collection table changed: {path}")
    return receipt


def collect_propagation(config: PropagationConfig) -> dict[str, object]:
    tasks = read_propagation_tasks(config.output.task_manifest)
    if len(tasks) != config.execution.expected_simulations:
        raise ValueError("Propagation collection task scope differs")
    destination = config.output.root / "collected"
    receipt_path = destination / "collection_receipt.json"
    if destination.exists():
        return _validate_propagation_collection(config)
    staging = config.output.root / f".collected.tmp-{os.getpid()}"
    if staging.exists():
        raise ValueError(f"Propagation collection staging exists: {staging}")
    rows_by_key: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    geometry_rows: list[dict[str, object]] = []
    try:
        staging.mkdir(parents=True)
        for task in tasks:
            receipt = _read_json(
                task.task_root / "_native_metrics/extraction_receipt.json",
                "propagation extraction receipt",
            )
            if (
                receipt.get("status") != "complete"
                or receipt.get("subject") != task.subject_id
                or receipt.get("target") != task.target
                or receipt.get("outcome_rows") != 3
                or receipt.get("geometry_rows") != 2
            ):
                raise ValueError(f"Propagation extraction scope differs: {task.task_id}")
            tables = receipt.get("tables")
            if not isinstance(tables, dict):
                raise ValueError(f"Propagation extraction lacks tables: {task.task_id}")
            for outcome, filename in TABLE_BY_OUTCOME.items():
                record = tables.get(filename)
                if not isinstance(record, dict):
                    raise ValueError(f"Propagation extraction lacks {filename}")
                path = Path(str(record["path"]))
                if sha256_file(path) != record.get("sha256"):
                    raise ValueError(f"Propagation extraction table changed: {path}")
                loaded = read_metric_table(
                    path,
                    float_fields=METRIC_FLOAT_FIELDS,
                    float_precision="round_trip",
                )
                if len(loaded) != 1:
                    raise ValueError(f"Expected one propagation metric row: {path}")
                row = loaded[0]
                if (
                    row.get("subject") != task.subject_id
                    or row.get("target") != task.target
                    or row.get("condition") != PROPAGATION_CONDITION
                    or row.get("outcome_mode") != outcome
                ):
                    raise ValueError(f"Propagation metric identity differs: {path}")
                rows_by_key[(task.target, outcome)].append(row)
            geometry_record = tables.get("geometry_audit.csv")
            if not isinstance(geometry_record, dict):
                raise ValueError("Propagation extraction lacks geometry audit")
            geometry_path = Path(str(geometry_record["path"]))
            if sha256_file(geometry_path) != geometry_record.get("sha256"):
                raise ValueError(f"Propagation geometry table changed: {geometry_path}")
            geometry_rows.extend(
                read_metric_table(
                    geometry_path, float_fields=(), float_precision="round_trip"
                )
            )
        table_receipts: dict[str, dict[str, object]] = {}
        for target in (target.name for target in config.targets):
            for outcome, filename in TABLE_BY_OUTCOME.items():
                rows = rows_by_key[(target, outcome)]
                if len(rows) != len(config.subjects):
                    raise ValueError(
                        f"Propagation collected cell {(target, outcome)} has "
                        f"{len(rows)} rows"
                    )
                path = staging / target / PROPAGATION_CONDITION / filename
                write_metric_table(path, rows)
                table_receipts[f"{target}/{outcome}"] = _table_record(
                    path, len(rows), relative_to=staging
                )
        if len(geometry_rows) != len(tasks) * 2:
            raise ValueError("Propagation geometry row count differs")
        geometry_path = staging / "geometry_audit.csv"
        write_metric_table(geometry_path, geometry_rows)
        receipt: dict[str, object] = {
            "schema_version": 1,
            "status": "complete",
            "workflow": "uncorrected_charm_propagation_collection",
            "created_utc": _utc_now(),
            "config_sha256": config.sha256,
            "subjects": len(config.subjects),
            "targets": len(config.targets),
            "source_simulations": len(tasks),
            "outcome_rows": sum(record["rows"] for record in table_receipts.values()),
            "geometry_rows": len(geometry_rows),
            "tables": table_receipts,
            "geometry_audit": _table_record(
                geometry_path, len(geometry_rows), relative_to=staging
            ),
            "exploratory_simnibs_401": True,
            "source_outputs_modified": False,
        }
        _write_json(staging / "collection_receipt.json", receipt)
        staging.replace(destination)
        return _read_json(receipt_path, "propagation collection receipt")
    except Exception:
        if staging.is_dir() and not staging.is_symlink():
            shutil.rmtree(staging)
        raise


def analyse_paired_propagation(config: PropagationConfig) -> dict[str, object]:
    _validate_propagation_collection(config)
    historical_root = (
        config.input.historical_collection_root
        / "collected"
        / config.analysis.historical_version
    )
    historical_receipt = validate_collection_receipt(
        historical_root,
        version=config.analysis.historical_version,
        subjects=config.subjects,
        repeat_count=config.analysis.historical_repeats,
    )
    new_rows: list[dict[str, object]] = []
    corrected_rows: list[dict[str, object]] = []
    source_hashes: dict[str, str] = {}
    for target in (target.name for target in config.targets):
        for outcome, filename in TABLE_BY_OUTCOME.items():
            new_path = (
                config.output.root
                / "collected"
                / target
                / PROPAGATION_CONDITION
                / filename
            )
            corrected_path = (
                historical_root
                / target
                / config.analysis.historical_condition
                / filename
            )
            new_rows.extend(
                read_metric_table(
                    new_path,
                    float_fields=METRIC_FLOAT_FIELDS,
                    float_precision="round_trip",
                )
            )
            corrected_rows.extend(
                read_metric_table(
                    corrected_path,
                    float_fields=METRIC_FLOAT_FIELDS,
                    float_precision="round_trip",
                )
            )
            source_hashes[str(new_path)] = sha256_file(new_path)
            source_hashes[str(corrected_path)] = sha256_file(corrected_path)
    paired, summaries = build_paired_comparison(
        new_rows=new_rows,
        corrected_rows=corrected_rows,
        subjects=config.subjects,
        targets=tuple(target.name for target in config.targets),
        outcomes=OUTCOMES,
        metric=config.analysis.metric,
        corrected_repeats=config.analysis.historical_repeats,
        bootstrap_draws=config.analysis.bootstrap_draws,
        bootstrap_seed=config.analysis.bootstrap_seed,
    )
    destination = config.output.root / "analysis"
    if destination.exists():
        receipt = _read_json(destination / "analysis_manifest.json", "analysis manifest")
        outputs = receipt.get("outputs")
        if (
            receipt.get("status") == "complete"
            and receipt.get("config_sha256") == config.sha256
            and isinstance(outputs, dict)
            and len(outputs) == 2
            and all(
                isinstance(record, dict)
                and Path(str(record.get("path", ""))).is_file()
                and sha256_file(Path(str(record["path"])))
                == record.get("sha256")
                for record in outputs.values()
            )
        ):
            return receipt
        raise ValueError(f"Refusing stale propagation analysis: {destination}")
    destination.mkdir(parents=True)
    paired_path = destination / "paired_subject_contrasts.csv"
    summary_path = destination / "target_outcome_summary.csv"
    write_metric_table(paired_path, paired)
    write_metric_table(summary_path, summaries)
    receipt = {
        "schema_version": 1,
        "status": "complete",
        "workflow": "uncorrected_charm_propagation_paired_analysis",
        "created_utc": _utc_now(),
        "config_sha256": config.sha256,
        "historical_collection_receipt_sha256": sha256_file(
            historical_root / "collection_receipt.json"
        ),
        "historical_collection_identity": {
            "version": historical_receipt["version"],
            "source_runs": historical_receipt["source_runs"],
        },
        "paired_rows": len(paired),
        "summary_rows": len(summaries),
        "participant_is_resampling_unit": True,
        "exploratory_simnibs_401": True,
        "independent_segmentation_repeatability": False,
        "sources": source_hashes,
        "outputs": {
            paired_path.name: _table_record(paired_path, len(paired)),
            summary_path.name: _table_record(summary_path, len(summaries)),
        },
    }
    _write_json(destination / "analysis_manifest.json", receipt)
    return receipt
