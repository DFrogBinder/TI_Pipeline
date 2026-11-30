from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from ti_current_repair.repeatability_v2.config import OUTCOMES
from ti_current_repair.repeatability_v2.extraction import TABLE_BY_OUTCOME
from ti_current_repair.repeatability_v2.inventory import sha256_file
from ti_current_repair.repeatability_v2.precision import write_metric_table
from ti_current_repair.repeatability_v2.propagation_analysis import (
    build_paired_comparison,
    collect_propagation,
)
from ti_current_repair.repeatability_v2.propagation_campaign import (
    preflight_propagation,
    read_propagation_tasks,
)
from ti_current_repair.repeatability_v2.propagation_config import (
    load_propagation_config,
)
from ti_current_repair.repeatability_v2.tests.test_propagation_campaign import (
    _fixture,
)


SUBJECTS = ("sub-a", "sub-b")
TARGETS = ("left_hippocampus", "right_m1")


def _rows():
    new_rows: list[dict[str, object]] = []
    corrected_rows: list[dict[str, object]] = []
    for subject_index, subject in enumerate(SUBJECTS):
        for target_index, target in enumerate(TARGETS):
            for outcome_index, outcome in enumerate(OUTCOMES):
                base = 0.1 + subject_index + target_index * 0.1 + outcome_index * 0.01
                corrected = [base + repeat * 0.001 for repeat in range(40)]
                corrected_mean = sum(corrected) / 40
                new_rows.append(
                    {
                        "subject": subject,
                        "target": target,
                        "outcome_mode": outcome,
                        "condition": "uncorrected_segmentation_mesh",
                        "roi_median_v_per_m": corrected_mean + 0.02,
                    }
                )
                corrected_rows.extend(
                    {
                        "subject": subject,
                        "target": target,
                        "outcome_mode": outcome,
                        "condition": "remesh",
                        "repeat": repeat + 1,
                        "roi_median_v_per_m": value,
                    }
                    for repeat, value in enumerate(corrected)
                )
    return new_rows, corrected_rows


def test_paired_comparison_uses_subjects_not_technical_repeats() -> None:
    new_rows, corrected_rows = _rows()
    paired, summaries = build_paired_comparison(
        new_rows=new_rows,
        corrected_rows=corrected_rows,
        subjects=SUBJECTS,
        targets=TARGETS,
        outcomes=OUTCOMES,
        metric="roi_median_v_per_m",
        corrected_repeats=40,
        bootstrap_draws=1000,
        bootstrap_seed=123,
    )

    assert len(paired) == 2 * 2 * 3
    assert len(summaries) == 2 * 3
    assert all(row["corrected_repeats"] == 40 for row in paired)
    assert all(row["paired_difference_v_per_m"] == pytest.approx(0.02) for row in paired)
    assert all(row["participants"] == 2 for row in summaries)
    assert all(row["technical_repeats_per_participant"] == 40 for row in summaries)
    assert all(row["participant_is_resampling_unit"] is True for row in summaries)
    assert all(row["mean_paired_difference_v_per_m"] == pytest.approx(0.02) for row in summaries)


def test_paired_comparison_bootstrap_is_reproducible() -> None:
    new_rows, corrected_rows = _rows()
    kwargs = dict(
        new_rows=new_rows,
        corrected_rows=corrected_rows,
        subjects=SUBJECTS,
        targets=TARGETS,
        outcomes=OUTCOMES,
        metric="roi_median_v_per_m",
        corrected_repeats=40,
        bootstrap_draws=200,
        bootstrap_seed=77,
    )
    _, first = build_paired_comparison(**kwargs)
    _, second = build_paired_comparison(**kwargs)
    assert first == second


def test_paired_comparison_rejects_incomplete_corrected_cell() -> None:
    new_rows, corrected_rows = _rows()
    incomplete = copy.deepcopy(corrected_rows)
    incomplete.pop()
    with pytest.raises(ValueError, match="exactly 40 corrected remesh runs"):
        build_paired_comparison(
            new_rows=new_rows,
            corrected_rows=incomplete,
            subjects=SUBJECTS,
            targets=TARGETS,
            outcomes=OUTCOMES,
            metric="roi_median_v_per_m",
            corrected_repeats=40,
            bootstrap_draws=100,
            bootstrap_seed=1,
        )


def test_paired_comparison_rejects_duplicate_new_result() -> None:
    new_rows, corrected_rows = _rows()
    duplicated = [*new_rows, dict(new_rows[0])]
    with pytest.raises(ValueError, match="exactly one uncorrected result"):
        build_paired_comparison(
            new_rows=duplicated,
            corrected_rows=corrected_rows,
            subjects=SUBJECTS,
            targets=TARGETS,
            outcomes=OUTCOMES,
            metric="roi_median_v_per_m",
            corrected_repeats=40,
            bootstrap_draws=100,
            bootstrap_seed=1,
        )


def test_collection_materializes_sixty_rows_and_relative_receipts(
    tmp_path: Path,
) -> None:
    config_path, _ = _fixture(tmp_path)
    config = load_propagation_config(config_path)
    preflight_propagation(config, write=True)
    tasks = read_propagation_tasks(config.output.task_manifest)
    for task in tasks:
        root = task.task_root / "_native_metrics"
        tables: dict[str, dict[str, str]] = {}
        common = {
            "subject": task.subject_id,
            "target": task.target,
            "condition": "uncorrected_segmentation_mesh",
            "repeat": 1,
            "repeat_tag": "seg_001",
            "simnibs_version": "4.0.1",
            "roi_mean_v_per_m": 0.2,
            "roi_median_v_per_m": 0.2,
            "roi_p95_v_per_m": 0.2,
            "achieved_roi_volume_mm3": 200.0,
            "finite_volume_mm3": 200.0,
            "finite_volume_fraction": 1.0,
        }
        for outcome, filename in TABLE_BY_OUTCOME.items():
            path = root / filename
            write_metric_table(path, [{**common, "outcome_mode": outcome}])
            tables[filename] = {"path": str(path), "sha256": sha256_file(path)}
        geometry_path = root / "geometry_audit.csv"
        write_metric_table(
            geometry_path,
            [
                {**common, "pair": 1, "geometry_sha256": "a" * 64},
                {**common, "pair": 2, "geometry_sha256": "b" * 64},
            ],
        )
        tables["geometry_audit.csv"] = {
            "path": str(geometry_path),
            "sha256": sha256_file(geometry_path),
        }
        (root / "extraction_receipt.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "subject": task.subject_id,
                    "target": task.target,
                    "outcome_rows": 3,
                    "geometry_rows": 2,
                    "tables": tables,
                }
            ),
            encoding="utf-8",
        )

    receipt = collect_propagation(config)
    assert receipt["status"] == "complete"
    assert receipt["source_simulations"] == 20
    assert receipt["outcome_rows"] == 60
    assert receipt["geometry_rows"] == 40
    for record in receipt["tables"].values():
        path = Path(record["path"])
        assert not path.is_absolute()
        assert (config.output.root / "collected" / path).is_file()
