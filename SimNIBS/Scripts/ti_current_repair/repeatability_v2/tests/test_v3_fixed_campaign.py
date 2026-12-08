from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from ti_current_repair.repeatability_v2.config import CANONICAL_SUBJECTS, TARGETS
from ti_current_repair.repeatability_v2.cli import build_parser
from ti_current_repair.repeatability_v2.campaign import current_code_commit
from ti_current_repair.repeatability_v2.hpc import build_sbatch_command
from ti_current_repair.repeatability_v2.precision import write_metric_table
from ti_current_repair.repeatability_v2.production_controller import (
    ControllerContract,
    append_receipt_row,
    build_controller_command,
    initialize_submission_receipt,
)
from ti_current_repair.repeatability_v2.simnibs_adapter import (
    SimNIBS326Adapter,
    grossman_max_ti,
)
from ti_current_repair.repeatability_v2.v3_fixed_campaign import (
    build_v3_source_inventory,
    build_v3_fixed_stage_plan,
    build_v3_fixed_wave_plan,
    extract_v3_fixed_task,
    prepare_v3_fixed_caches,
    select_v3_cache_sources,
    validate_v3_fixed_records,
    validate_v3_source_selection,
)
from ti_current_repair.repeatability_v2.v3_fixed_profile import V3FixedProfile
from ti_current_repair.repeatability_v2.v3_fixed_production import (
    V3_CONTROLLER_CONTRACT,
    build_v3_fixed_profile_file,
    preflight_v3_fixed_campaign,
    probe_v3_fixed_runtime,
    recover_v3_stage,
    release_v3_wave,
)


HARMONIZED_RUNTIME = {
    "simnibs_version": "3.2.6",
    "simnibs_module": "SimNIBS/3.2.6-foss-2023a",
    "backend": "simnibs-3.2.6-harmonized-corrected-label-v2",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _selection_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for target in TARGETS:
        for subject in CANONICAL_SUBJECTS:
            for repeat in range(1, 41):
                rows.append(
                    {
                        "subject": subject,
                        "version": "simnibs326",
                        "target": target,
                        "condition": "remesh",
                        "repeat": repeat,
                        "repeat_tag": f"repeat_{repeat:03d}",
                        "simnibs_version": "3.2.6",
                        "preliminary": True,
                        "schema_version": 2,
                        "outcome_mode": "ti_target",
                        "stored_field_dtype": "float64",
                        "analysis_dtype": "float64",
                        "source_msh_path": (
                            f"/dataset/data/simnibs326/{target}/"
                            f"{subject}_repeatability/remesh/repeats/"
                            f"repeat_{repeat:03d}/{subject}/anat/SimNIBS/Output/"
                            f"{subject}/TI.msh"
                        ),
                        "source_msh_sha256": f"{repeat:064x}",
                        "roi_median_v_per_m": float(repeat),
                    }
                )
    return rows


def test_selection_covers_20_cells_and_uses_lowest_repeat_median_tie() -> None:
    selected = select_v3_cache_sources(_selection_rows())
    assert len(selected) == 20
    assert {
        (row["subject"], row["target"], row["repeat"])
        for row in selected
    } == {
        (subject, target, 20)
        for subject in CANONICAL_SUBJECTS
        for target in TARGETS
    }
    assert all(row["selection_only"] is True for row in selected)
    assert all(row["final_results_eligible"] is False for row in selected)
    assert all(row["cell_median_v_per_m"] == 20.5 for row in selected)


@pytest.mark.parametrize(
    ("mutation", "match"),
    (
        ("wrong_subject", "canonical cohort"),
        ("missing_repeat", "800"),
        ("duplicate", "Duplicate"),
        ("wrong_version", "3.2.6"),
        ("wrong_dtype", "float64"),
        ("not_preliminary", "selection-only"),
    ),
)
def test_selection_rows_fail_closed(mutation: str, match: str) -> None:
    rows = _selection_rows()
    if mutation == "wrong_subject":
        rows[0]["subject"] = "sub-not-canonical"
    elif mutation == "missing_repeat":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = dict(rows[-2])
    elif mutation == "wrong_version":
        rows[0]["simnibs_version"] = "4.0.1"
    elif mutation == "wrong_dtype":
        rows[0]["stored_field_dtype"] = "float32"
    elif mutation == "not_preliminary":
        rows[0]["preliminary"] = False
    with pytest.raises(ValueError, match=match):
        select_v3_cache_sources(rows)


def _write_selected_source(
    dataset_root: Path,
    *,
    subject: str,
    target: str,
    repeat: int,
) -> dict[str, object]:
    output = (
        dataset_root
        / "data"
        / "simnibs326"
        / target
        / f"{subject}_repeatability"
        / "remesh"
        / "repeats"
        / f"repeat_{repeat:03d}"
        / subject
        / "anat"
        / "SimNIBS"
        / "Output"
        / subject
    )
    output.mkdir(parents=True, exist_ok=True)
    ti = output / "TI.msh"
    pair1 = output / f"{subject}_TDCS_1_scalar.msh"
    pair2 = output / f"{subject}_TDCS_2_scalar.msh"
    ti.write_text(f"ti:{subject}:{target}:{repeat}", encoding="utf-8")
    pair1.write_text(f"field:geometry:{subject}:{target}:pair1", encoding="utf-8")
    pair2.write_text(f"field:geometry:{subject}:{target}:pair2", encoding="utf-8")
    manifest_path = output.parents[3] / "task_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "subject": subject,
                "condition": "remesh",
                "repeat_index": repeat,
                "repeat_tag": f"repeat_{repeat:03d}",
                "stimulation": {
                    "pair1": {
                        "anode": "F8",
                        "cathode": "P7",
                        "current_a": 0.002,
                    },
                    "pair2": {
                        "anode": "F7",
                        "cathode": "P8",
                        "current_a": 0.0015,
                    },
                    "electrode": {
                        "radius_mm": 10.0,
                        "thickness_mm": 2.0,
                        "shape": "ellipse",
                        "conductivity": 1.4,
                    },
                },
                "simnibs_326_harmonized_runtime": HARMONIZED_RUNTIME,
            }
        ),
        encoding="utf-8",
    )
    return {
        "subject": subject,
        "target": target,
        "repeat": repeat,
        "repeat_tag": f"repeat_{repeat:03d}",
        "source_msh_path": str(ti),
        "source_msh_sha256": _sha256(ti),
        "selection_only": True,
        "final_results_eligible": False,
        "cell_median_v_per_m": 0.25,
        "roi_median_v_per_m": 0.25,
    }


def test_selected_source_requires_exact_harmonized_manifest_and_pair_meshes(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    selection = _write_selected_source(
        dataset,
        subject=CANONICAL_SUBJECTS[0],
        target=TARGETS[0],
        repeat=20,
    )
    result = validate_v3_source_selection(selection, dataset_root=dataset)
    assert result["status"] == "ready"
    assert result["runtime"] == HARMONIZED_RUNTIME
    assert set(result["component_geometry_paths"]) == {"1", "2"}


def test_selected_source_accepts_and_retains_richer_harmonized_runtime(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    selection = _write_selected_source(
        dataset,
        subject=CANONICAL_SUBJECTS[0],
        target=TARGETS[0],
        repeat=20,
    )
    ti = Path(str(selection["source_msh_path"]))
    manifest = ti.parents[4] / "task_manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    runtime = {
        **HARMONIZED_RUNTIME,
        "config": "/campaign/_pipeline/configs/remesh_only.json",
        "harmonized_map_sha256": "a" * 64,
        "headmodel_manifest_sha256": "b" * 64,
        "headmodel_marker_sha256": "c" * 64,
        "headmodel_promotion_sha256": "d" * 64,
        "headmodel_root": "/campaign/headmodels",
    }
    payload["simnibs_326_harmonized_runtime"] = runtime
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    result = validate_v3_source_selection(selection, dataset_root=dataset)

    assert result["runtime"] == runtime


@pytest.mark.parametrize(
    ("damage", "match"),
    (
        ("changed_ti", "hash"),
        ("missing_pair", "pair-2"),
        ("symlink_pair", "symbolic"),
        ("wrong_runtime", "harmonized runtime"),
        ("missing_electrode", "stimulation provenance"),
    ),
)
def test_selected_source_rejects_unsafe_or_changed_provenance(
    tmp_path: Path,
    damage: str,
    match: str,
) -> None:
    dataset = tmp_path / "dataset"
    selection = _write_selected_source(
        dataset,
        subject=CANONICAL_SUBJECTS[0],
        target=TARGETS[0],
        repeat=20,
    )
    ti = Path(str(selection["source_msh_path"]))
    pair2 = ti.with_name(f"{CANONICAL_SUBJECTS[0]}_TDCS_2_scalar.msh")
    manifest = ti.parents[4] / "task_manifest.json"
    if damage == "changed_ti":
        ti.write_text("changed", encoding="utf-8")
    elif damage == "missing_pair":
        pair2.unlink()
    elif damage == "symlink_pair":
        pair2.unlink()
        pair2.symlink_to(ti)
    elif damage == "wrong_runtime":
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        payload["simnibs_326_harmonized_runtime"]["backend"] = "wrong"
        manifest.write_text(json.dumps(payload), encoding="utf-8")
    elif damage == "missing_electrode":
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        payload["stimulation"].pop("electrode")
        manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        validate_v3_source_selection(selection, dataset_root=dataset)


def _write_full_source_inventory(
    dataset: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    metric_rows: list[dict[str, object]] = []
    geometry_rows: list[dict[str, object]] = []
    for target in TARGETS:
        for subject in CANONICAL_SUBJECTS:
            for repeat in range(1, 41):
                source = _write_selected_source(
                    dataset,
                    subject=subject,
                    target=target,
                    repeat=repeat,
                )
                ti = Path(str(source["source_msh_path"]))
                manifest = ti.parents[4] / "task_manifest.json"
                metric_rows.append(
                    {
                        **source,
                        "roi_median_v_per_m": float(repeat),
                        "version": "simnibs326",
                        "condition": "remesh",
                        "simnibs_version": "3.2.6",
                        "preliminary": True,
                        "schema_version": 2,
                        "outcome_mode": "ti_target",
                        "stored_field_dtype": "float64",
                        "analysis_dtype": "float64",
                    }
                )
                for pair in (1, 2):
                    component = ti.with_name(f"{subject}_TDCS_{pair}_scalar.msh")
                    geometry_rows.append(
                        {
                            "subject": subject,
                            "version": "simnibs326",
                            "target": target,
                            "condition": "remesh",
                            "repeat": repeat,
                            "repeat_tag": f"repeat_{repeat:03d}",
                            "simnibs_version": "3.2.6",
                            "preliminary": True,
                            "pair": pair,
                            "geometry_sha256": hashlib.sha256(
                                f"{subject}:{target}:{repeat}:{pair}".encode()
                            ).hexdigest(),
                            "source_msh_path": str(component),
                            "source_msh_sha256": _sha256(component),
                            "task_manifest": str(manifest),
                            "task_manifest_sha256": _sha256(manifest),
                        }
                    )
    return metric_rows, geometry_rows


def test_full_v3_source_inventory_hashes_all_2400_native_meshes(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    metric_rows, geometry_rows = _write_full_source_inventory(dataset)
    inventory = build_v3_source_inventory(
        metric_rows, geometry_rows, dataset_root=dataset
    )
    assert inventory["status"] == "ready"
    assert inventory["ti_meshes"] == 800
    assert inventory["component_meshes"] == 1600
    assert len(inventory["selections"]) == 20
    assert {row["repeat"] for row in inventory["selections"]} == {20}

    changed = Path(str(geometry_rows[-1]["source_msh_path"]))
    changed.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="mesh hash"):
        build_v3_source_inventory(metric_rows, geometry_rows, dataset_root=dataset)


class _CacheAdapter:
    version = "3.2.6"

    def __init__(self) -> None:
        self.stripped: list[tuple[Path, Path]] = []

    @staticmethod
    def geometry_sha256(path: Path) -> str:
        geometry = path.read_text(encoding="utf-8").removeprefix("field:")
        return hashlib.sha256(geometry.encode()).hexdigest()

    def strip_result_fields(self, source: Path, output: Path) -> Path:
        self.stripped.append((source, output))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            source.read_text(encoding="utf-8").removeprefix("field:"),
            encoding="utf-8",
        )
        return output

    @staticmethod
    def solver_metadata(
        source: Path,
        *,
        pair: int,
        stimulation: dict[str, object],
    ) -> dict[str, object]:
        pair_config = stimulation[f"pair{pair}"]
        current = float(pair_config["current_a"])
        return {
            "pair": pair,
            "currents_a": [current, -current],
            "conductivity_by_tag": {"1": 0.126, "2": 0.275, "501": 1.4},
            "electrode_surface_tags": [2101, 2102],
            "electrode_names": [pair_config["anode"], pair_config["cathode"]],
            "solver_options": None,
            "n_workers": 8,
        }


def test_cache_preparation_builds_20_manifests_and_40_pair_meshes(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    selections = [
        validate_v3_source_selection(
            _write_selected_source(
                dataset, subject=subject, target=target, repeat=20
            ),
            dataset_root=dataset,
        )
        for target in TARGETS
        for subject in CANONICAL_SUBJECTS
    ]
    adapter = _CacheAdapter()
    caches = prepare_v3_fixed_caches(
        selections,
        cache_root=tmp_path / "cache",
        adapter=adapter,
    )
    assert len(caches) == 20
    assert len(adapter.stripped) == 40
    assert all(cache["status"] == "ready" for cache in caches)
    assert all(cache["result_fields_removed"] is True for cache in caches)
    assert all(cache["pair_specific"] is True for cache in caches)
    for cache in caches:
        assert cache["geometry_sha256"] == cache["source_geometry_sha256"]
        for path in map(Path, cache["pair_caches"].values()):
            assert "field:" not in path.read_text(encoding="utf-8")


def test_cache_preparation_accepts_richer_validated_runtime(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    source = _write_selected_source(
        dataset,
        subject=CANONICAL_SUBJECTS[0],
        target=TARGETS[0],
        repeat=20,
    )
    ti = Path(str(source["source_msh_path"]))
    manifest = ti.parents[4] / "task_manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["simnibs_326_harmonized_runtime"] = {
        **HARMONIZED_RUNTIME,
        "config": "/campaign/_pipeline/configs/remesh_only.json",
        "harmonized_map_sha256": "a" * 64,
        "headmodel_manifest_sha256": "b" * 64,
        "headmodel_marker_sha256": "c" * 64,
        "headmodel_promotion_sha256": "d" * 64,
        "headmodel_root": "/campaign/headmodels",
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    selection = validate_v3_source_selection(source, dataset_root=dataset)

    caches = prepare_v3_fixed_caches(
        [selection],
        cache_root=tmp_path / "cache",
        adapter=_CacheAdapter(),
    )

    assert len(caches) == 1
    assert caches[0]["status"] == "ready"


def test_cache_preparation_refuses_incomplete_existing_cell(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    selection = validate_v3_source_selection(
        _write_selected_source(
            dataset,
            subject=CANONICAL_SUBJECTS[0],
            target=TARGETS[0],
            repeat=20,
        ),
        dataset_root=dataset,
    )
    incomplete = tmp_path / "cache" / CANONICAL_SUBJECTS[0] / TARGETS[0]
    incomplete.mkdir(parents=True)
    (incomplete / "partial.msh").write_text("partial", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Refusing to overwrite incomplete"):
        prepare_v3_fixed_caches(
            [selection], cache_root=tmp_path / "cache", adapter=_CacheAdapter()
        )
    recovered = prepare_v3_fixed_caches(
        [selection],
        cache_root=tmp_path / "cache",
        adapter=_CacheAdapter(),
        allow_invalid_cache_recovery=True,
    )
    assert len(recovered) == 1
    assert recovered[0]["status"] == "ready"
    archives = list(
        (tmp_path / "cache" / "_superseded" / CANONICAL_SUBJECTS[0] / TARGETS[0]).glob(
            "attempt_*"
        )
    )
    assert len(archives) == 1
    assert (archives[0] / "partial.msh").is_file()


def _profile_payload(tmp_path: Path) -> dict[str, object]:
    return {
        "schema_version": 1,
        "workflow": "simnibs326_exact_fixed_geometry_v1",
        "simnibs_version": "3.2.6",
        "simnibs_module": "SimNIBS/3.2.6-foss-2023a",
        "source_backend": "simnibs-3.2.6-harmonized-corrected-label-v2",
        "subjects": list(CANONICAL_SUBJECTS),
        "targets": list(TARGETS),
        "repeat_count": 40,
        "dataset_root": str(tmp_path / "dataset"),
        "dataset_completion_receipt_sha256": "a" * 64,
        "selection_receipt": str(tmp_path / "selection" / "receipt.json"),
        "selection_receipt_sha256": "b" * 64,
        "selection_tables": {
            target: str(tmp_path / "selection" / f"{target}.csv")
            for target in TARGETS
        },
        "geometry_audit_table": str(tmp_path / "selection" / "geometry_audit.csv"),
        "atlas_paths": {
            subject: str(tmp_path / "atlases" / f"{subject}.nii.gz")
            for subject in CANONICAL_SUBJECTS
        },
        "atlas_sha256": {subject: "c" * 64 for subject in CANONICAL_SUBJECTS},
        "cache_root": str(tmp_path / "new-cache"),
        "output_root": str(tmp_path / "new-output"),
        "campaign_root": str(tmp_path / "new-campaign"),
        "log_root": str(tmp_path / "new-logs"),
    }


def test_v3_profile_pins_full_scope_and_new_isolated_roots(tmp_path: Path) -> None:
    profile = V3FixedProfile.from_mapping(_profile_payload(tmp_path))
    assert profile.expected_simulations == 800
    assert profile.expected_component_solves == 1600
    assert profile.cache_tasks == 20
    assert profile.simnibs_module == "SimNIBS/3.2.6-foss-2023a"
    assert profile.geometry_audit_table.name == "geometry_audit.csv"
    assert set(profile.atlas_paths) == set(CANONICAL_SUBJECTS)


@pytest.mark.parametrize("field", ("cache_root", "output_root", "campaign_root"))
def test_v3_profile_rejects_existing_output_roots(tmp_path: Path, field: str) -> None:
    payload = _profile_payload(tmp_path)
    Path(str(payload[field])).mkdir(parents=True)
    with pytest.raises(ValueError, match="new and isolated"):
        V3FixedProfile.from_mapping(payload)


def test_v3_profile_runtime_mode_accepts_only_existing_directories(
    tmp_path: Path,
) -> None:
    payload = _profile_payload(tmp_path)
    for field in ("cache_root", "output_root", "campaign_root", "log_root"):
        Path(str(payload[field])).mkdir()
    profile = V3FixedProfile.from_mapping(payload, require_new_roots=False)
    assert profile.campaign_root.is_dir()
    Path(str(payload["log_root"])).rmdir()
    Path(str(payload["log_root"])).write_text("not a directory", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a directory"):
        V3FixedProfile.from_mapping(payload, require_new_roots=False)


def test_v3_profile_rejects_wrong_version_or_cohort(tmp_path: Path) -> None:
    payload = _profile_payload(tmp_path)
    payload["simnibs_version"] = "4.6.0"
    with pytest.raises(ValueError, match="3.2.6"):
        V3FixedProfile.from_mapping(payload)
    payload = _profile_payload(tmp_path)
    payload["subjects"] = list(CANONICAL_SUBJECTS[:-1])
    with pytest.raises(ValueError, match="canonical cohort"):
        V3FixedProfile.from_mapping(payload)


def test_v3_profile_rejects_blank_or_relative_production_roots(
    tmp_path: Path,
) -> None:
    payload = _profile_payload(tmp_path)
    payload["cache_root"] = ""
    with pytest.raises(ValueError, match="non-blank absolute"):
        V3FixedProfile.from_mapping(payload)
    payload = _profile_payload(tmp_path)
    payload["cache_root"] = "relative-cache"
    with pytest.raises(ValueError, match="non-blank absolute"):
        V3FixedProfile.from_mapping(payload)


@pytest.mark.parametrize(
    ("field", "source_root"),
    (
        ("cache_root", "selection"),
        ("output_root", "atlases"),
    ),
)
def test_v3_profile_rejects_production_roots_overlapping_read_only_inputs(
    tmp_path: Path, field: str, source_root: str
) -> None:
    payload = _profile_payload(tmp_path)
    payload[field] = str(tmp_path / source_root)
    with pytest.raises(ValueError, match="overlaps a read-only input"):
        V3FixedProfile.from_mapping(payload)


def test_v3_native_extraction_uses_hash_bound_atlas_and_fixed_manifest(
    tmp_path: Path,
) -> None:
    payload = _profile_payload(tmp_path)
    for subject, raw_path in payload["atlas_paths"].items():
        atlas = Path(raw_path)
        atlas.parent.mkdir(parents=True, exist_ok=True)
        atlas.write_text(f"atlas:{subject}", encoding="utf-8")
        payload["atlas_sha256"][subject] = _sha256(atlas)
    profile = V3FixedProfile.from_mapping(payload)
    task_root = (
        profile.output_root
        / CANONICAL_SUBJECTS[0]
        / TARGETS[0]
        / "fixed_mesh"
        / "repeat_001"
    )
    task_root.mkdir(parents=True)
    manifest = task_root / "task_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "status": "complete",
                "simnibs_version": "3.2.6",
                "subject": CANONICAL_SUBJECTS[0],
                "target": TARGETS[0],
                "condition": "fixed_mesh",
                "repeat": 1,
                "repeat_tag": "repeat_001",
                "electrode_placement_invoked": False,
            }
        ),
        encoding="utf-8",
    )
    calls: list[dict[str, Path]] = []

    def extractor(**kwargs):
        calls.append(kwargs)
        return {"status": "complete"}

    result = extract_v3_fixed_task(profile, 0, extractor=extractor)
    assert result == {"status": "complete"}
    assert calls == [
        {
            "manifest_path": manifest,
            "atlas_path": profile.atlas_paths[CANONICAL_SUBJECTS[0]],
            "output_root": task_root / "_native_metrics",
        }
    ]

    profile.atlas_paths[CANONICAL_SUBJECTS[0]].write_text(
        "changed", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="atlas hash"):
        extract_v3_fixed_task(profile, 0, extractor=extractor)


def test_v3_adapter_handles_legacy_elementdata_and_fem_signatures(
    tmp_path: Path,
) -> None:
    calls: dict[str, object] = {}

    class V3ElementData:
        def __init__(self, value, field_name=""):
            self.value = np.asarray(value)
            self.field_name = field_name
            self.mesh = None

    mesh = SimpleNamespace(
        elm=SimpleNamespace(tag1=np.asarray([1, 2, 501], dtype=np.int32))
    )

    class MeshIO:
        ElementData = V3ElementData

        @staticmethod
        def read_msh(path: str):
            return mesh

        @staticmethod
        def write_msh(result, path: str) -> None:
            calls["written_dtype"] = result.field["E"].value.dtype
            Path(path).write_text("field", encoding="utf-8")

    class Fem:
        @staticmethod
        def tdcs(mesh, cond, currents, electrode_surface_tags, solver_options=None):
            calls["tdcs"] = {
                "cond_mesh": cond.mesh,
                "currents": currents,
                "tags": electrode_surface_tags,
                "solver_options": solver_options,
            }
            return SimpleNamespace(mesh=mesh)

        @staticmethod
        def calc_fields(potential, fields, cond=None):
            calls["calc_fields"] = {"fields": fields, "cond": cond}
            return SimpleNamespace(
                field={
                    "E": SimpleNamespace(
                        value=np.asarray([[1.0, 2.0, 3.0]], dtype=np.float64)
                    )
                }
            )

    geometry = tmp_path / "geometry.msh"
    geometry.write_text("geometry", encoding="utf-8")
    adapter = SimNIBS326Adapter(fem_module=Fem, mesh_io_module=MeshIO)
    result = adapter.solve_existing_mesh(
        geometry,
        tmp_path / "field.msh",
        {
            "conductivity_by_tag": {"1": 0.126, "2": 0.275, "501": 1.4},
            "currents_a": [0.002, -0.002],
            "electrode_surface_tags": [2101, 2102],
            "solver_options": "-ksp_type cg",
            "n_workers": 8,
        },
    )
    assert result.is_file()
    assert calls["tdcs"] == {
        "cond_mesh": mesh,
        "currents": [0.002, -0.002],
        "tags": [2101, 2102],
        "solver_options": "-ksp_type cg",
    }
    assert calls["calc_fields"]["fields"] == "E"
    assert calls["written_dtype"] == np.dtype(np.float64)


def _v3_solver_metadata_fixture(
    tmp_path: Path,
    *,
    conductivity_values: np.ndarray | None = None,
    surface_tags: tuple[int, ...] = (2101, 2102, 1501),
) -> tuple[SimNIBS326Adapter, Path, dict[str, object]]:
    tetra_tags = (1, 1, 2, 501, 502)
    tags = np.asarray((*tetra_tags, *surface_tags), dtype=np.int64)
    element_types = np.asarray(
        (*(4 for _ in tetra_tags), *(2 for _ in surface_tags)), dtype=np.int64
    )
    mesh = SimpleNamespace(
        elm=SimpleNamespace(tag1=tags, elm_type=element_types),
    )
    values = (
        np.asarray(
            [0.126, 0.126, 0.276, 1.4, 1.4, *(0.0 for _ in surface_tags)],
            dtype=np.float64,
        )
        if conductivity_values is None
        else conductivity_values
    )

    class MeshIO:
        @staticmethod
        def read_msh(path: str):
            return mesh

    class TDCSList:
        def __init__(self):
            self.mesh = None
            self.currents = []
            self.solver_options = "-ksp_type cg"
            standard = [
                SimpleNamespace(name="WM", value=999.0),
                SimpleNamespace(name="GM", value=999.0),
                SimpleNamespace(name="CSF", value=999.0),
                SimpleNamespace(name="Skull", value=999.0),
                SimpleNamespace(name="Scalp", value=999.0),
                SimpleNamespace(name="Eye", value=999.0),
                SimpleNamespace(name="Muscle", value=999.0),
                SimpleNamespace(name="Saline", value=999.0),
            ]
            self.cond = [
                SimpleNamespace(name=None, value=None) for _ in range(1000)
            ]
            self.cond[: len(standard)] = standard

        def cond2elmdata(self, source_mesh):
            assert source_mesh is mesh
            assert self.mesh is mesh
            assert {
                item.name: item.value
                for item in self.cond
                if item.name is not None
            } == {
                "WM": 0.126,
                "GM": 0.276,
                "CSF": 1.65,
                "Skull": 0.01,
                "Scalp": 0.465,
                "Eye": 0.5,
                "Muscle": 0.16,
                "Saline": 1.4,
            }
            assert self.cond[500].value == 1.4
            assert self.cond[501].value == 1.4
            return SimpleNamespace(value=values)

    geometry = tmp_path / "pair-geometry.msh"
    geometry.write_text("geometry", encoding="utf-8")
    adapter = SimNIBS326Adapter(
        fem_module=SimpleNamespace(),
        mesh_io_module=MeshIO,
        sim_struct_module=SimpleNamespace(TDCSLIST=TDCSList),
    )
    stimulation = {
        "pair1": {"anode": "F8", "cathode": "P7", "current_a": 0.002},
        "pair2": {"anode": "F7", "cathode": "P8", "current_a": 0.0015},
        "electrode": {
            "radius_mm": 10.0,
            "thickness_mm": 2.0,
            "shape": "ellipse",
            "conductivity": 1.4,
        },
    }
    return adapter, geometry, stimulation


def test_v3_solver_metadata_replays_source_conductivities_without_placement(
    tmp_path: Path,
) -> None:
    adapter, geometry, stimulation = _v3_solver_metadata_fixture(tmp_path)
    metadata = adapter.solver_metadata(
        geometry, pair=1, stimulation=stimulation
    )
    assert metadata == {
        "pair": 1,
        "currents_a": [0.002, -0.002],
        "conductivity_by_tag": {
            "1": 0.126,
            "2": 0.276,
            "501": 1.4,
            "502": 1.4,
        },
        "electrode_surface_tags": [2101, 2102],
        "electrode_names": ["F8", "P7"],
        "solver_options": "-ksp_type cg",
        "n_workers": 8,
        "conductivity_runtime_names": [
            "CSF",
            "Eye",
            "GM",
            "Muscle",
            "Saline",
            "Scalp",
            "Skull",
            "WM",
        ],
        "electrode_placement_invoked": False,
    }


@pytest.mark.parametrize(
    ("damage", "match"),
    (
        ("vary_within_tag", "varies within element tag 1"),
        ("missing_surface", "electrode stimulation surfaces"),
        ("non_float64", "float64"),
    ),
)
def test_v3_solver_metadata_fails_closed_on_ambiguous_source_mesh(
    tmp_path: Path, damage: str, match: str
) -> None:
    values = None
    surface_tags = (2101, 2102, 1501)
    if damage == "vary_within_tag":
        values = np.asarray(
            [0.126, 0.127, 0.276, 1.4, 1.4, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
    elif damage == "missing_surface":
        surface_tags = (2101, 1501)
    elif damage == "non_float64":
        values = np.asarray(
            [0.126, 0.126, 0.276, 1.4, 1.4, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )
    adapter, geometry, stimulation = _v3_solver_metadata_fixture(
        tmp_path, conductivity_values=values, surface_tags=surface_tags
    )
    with pytest.raises(ValueError, match=match):
        adapter.solver_metadata(geometry, pair=1, stimulation=stimulation)


def test_grossman_maximum_envelope_matches_fixed_vector_fixture() -> None:
    first = np.asarray(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    second = np.asarray(
        [[0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    result = grossman_max_ti(first, second)
    assert result.dtype == np.float64
    assert result == pytest.approx(np.asarray([1.0, np.sqrt(2.0), 0.0]))


def test_v3_fixed_stage_and_wave_plan_is_full_scope_and_qos_safe() -> None:
    stages = build_v3_fixed_stage_plan()
    assert [(stage.name, stage.task_count) for stage in stages] == [
        ("cache_preparation", 20),
        ("fixed_simulation", 800),
        ("native_extraction", 800),
        ("final_validation", 1),
    ]
    fixed = stages[1]
    assert (fixed.cpus, fixed.memory_gb, fixed.walltime, fixed.concurrency) == (
        8,
        32,
        "08:00:00",
        50,
    )
    waves = build_v3_fixed_wave_plan()
    assert [wave.key for wave in waves] == [
        "cache_preparation",
        "fixed_simulation",
        "extraction_and_validation",
    ]
    assert [wave.submitted_job_slots for wave in waves] == [21, 801, 801]
    assert waves[-1].jobs[-1].depends_on == ("native_extraction",)


def test_v3_sbatch_command_uses_isolated_environment_and_exact_resources(
    tmp_path: Path,
) -> None:
    fixed = build_v3_fixed_stage_plan()[1]
    command = build_sbatch_command(
        stage=fixed,
        worker_script=tmp_path / "worker.slurm",
        dependency_job_ids=("123",),
        profile=tmp_path / "profile.json",
        log_root=tmp_path / "logs",
        environment_prefix="V3_FIXED",
        job_name_prefix="repv3-fixed",
        extra_exports={"V3_FIXED_LOG_ROOT": str(tmp_path / "logs")},
    )
    assert "--array=0-799%50" in command
    assert "--cpus-per-task=8" in command
    assert "--mem=32G" in command
    assert "--time=08:00:00" in command
    assert "--job-name=repv3-fixed-fixed_simulation" in command
    export = next(value for value in command if value.startswith("--export="))
    assert "V3_FIXED_STAGE=fixed_simulation" in export
    assert f"V3_FIXED_PROFILE={tmp_path / 'profile.json'}" in export
    assert f"V3_FIXED_LOG_ROOT={tmp_path / 'logs'}" in export
    assert "V2_STAGE=" not in export


def test_v3_controller_command_uses_exact_326_contract(tmp_path: Path) -> None:
    contract = ControllerContract(
        simnibs_module="SimNIBS/3.2.6-foss-2023a",
        expected_version="3.2.6",
        environment_prefix="V3_FIXED",
        job_name_prefix="repv3-fixed",
    )
    command = build_controller_command(
        wave=build_v3_fixed_wave_plan()[0],
        receipt_path=tmp_path / "receipt.tsv",
        profile_path=tmp_path / "profile.json",
        controller_script=tmp_path / "controller.slurm",
        log_root=tmp_path / "logs",
        simnibs_module="SimNIBS/3.2.6-foss-2023a",
        python_bin="python",
        dependency_job_ids=("123",),
        worker_script=tmp_path / "worker.slurm",
        contract=contract,
    )
    assert "--job-name=repv3-fixed-controller-cache_preparation" in command
    assert "--dependency=afterok:123" in command
    export = next(value for value in command if value.startswith("--export="))
    assert "V3_FIXED_COMPLETED_WAVE=cache_preparation" in export
    assert "V3_FIXED_PROFILE=" in export
    assert "V3_FIXED_SUBMISSION_RECEIPT=" in export
    assert "EXPECTED_SIMNIBS_VERSION=3.2.6" in export
    assert "V2_PROFILE=" not in export


def test_v3_sparse_recovery_array_preserves_original_task_indices(
    tmp_path: Path,
) -> None:
    fixed = build_v3_fixed_stage_plan()[1]
    command = build_sbatch_command(
        stage=fixed,
        worker_script=tmp_path / "worker.slurm",
        dependency_job_ids=(),
        profile=tmp_path / "profile.json",
        log_root=tmp_path / "logs",
        environment_prefix="V3_FIXED",
        job_name_prefix="repv3-fixed",
        array_indices=(0, 4, 5, 6, 799),
    )
    assert "--array=0,4-6,799%50" in command
    export = next(value for value in command if value.startswith("--export="))
    assert "V3_FIXED_TASK_OFFSET=" not in export


def test_v3_wave_release_uses_only_v3_environment_and_exact_runtime(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    initialize_submission_receipt(receipt)
    commands: list[list[str]] = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=f"{900 + len(commands)}\n")

    result = release_v3_wave(
        wave=build_v3_fixed_wave_plan()[0],
        receipt_path=receipt,
        profile_path=tmp_path / "profile.json",
        worker_script=tmp_path / "worker.slurm",
        controller_script=tmp_path / "controller.slurm",
        log_root=tmp_path / "logs",
        python_bin="python",
        command_runner=run,
    )
    assert result["wave"] == "cache_preparation"
    assert len(commands) == 2
    worker_export = next(
        value for value in commands[0] if value.startswith("--export=")
    )
    controller_export = next(
        value for value in commands[1] if value.startswith("--export=")
    )
    assert "V3_FIXED_STAGE=cache_preparation" in worker_export
    assert "V2_STAGE=" not in worker_export
    assert "SIMNIBS_MODULE=SimNIBS/3.2.6-foss-2023a" in worker_export
    assert "V3_FIXED_ALLOW_INVALID_RECOVERY=" not in worker_export
    assert "V3_FIXED_COMPLETED_WAVE=cache_preparation" in controller_export
    assert "EXPECTED_SIMNIBS_VERSION=3.2.6" in controller_export
    assert V3_CONTROLLER_CONTRACT.expected_version == "3.2.6"


def test_v3_recovery_submits_only_audited_invalid_indices_and_new_receipts(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "cache_preparation\t100\t\n"
        "controller_after_cache_preparation\t101\tafterok:100\n"
        "fixed_simulation\t200\t\n"
        "controller_after_fixed_simulation\t201\tafterok:200\n",
        encoding="utf-8",
    )
    commands: list[list[str]] = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=f"{300 + len(commands)}\n")

    result = recover_v3_stage(
        profile=SimpleNamespace(),
        stage="fixed_simulation",
        failed_controller_job_id="201",
        receipt_path=receipt,
        profile_path=tmp_path / "profile.json",
        worker_script=tmp_path / "worker.slurm",
        controller_script=tmp_path / "controller.slurm",
        log_root=tmp_path / "logs",
        python_bin="python",
        audit_function=lambda _profile, _stage: {
            "stage": "fixed_simulation",
            "invalid_indices": [4, 5, 6, 799],
            "reasons": {"4": "missing manifest"},
        },
        command_runner=run,
    )
    assert result["invalid_indices"] == [4, 5, 6, 799]
    assert "--array=4-6,799%50" in commands[0]
    recovery_export = next(
        value for value in commands[0] if value.startswith("--export=")
    )
    assert "V3_FIXED_ALLOW_INVALID_RECOVERY=1" in recovery_export
    assert "--dependency=afterok:301" in commands[1]
    rows = receipt.read_text(encoding="utf-8")
    assert "fixed_simulation_recovery_001\t301\t" in rows
    assert (
        "controller_recovery_001_after_fixed_simulation\t302\tafterok:301"
        in rows
    )
    assert "fixed_simulation\t200\t" in rows


def test_v3_recovery_attaches_missing_controller_without_duplicate_worker(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "cache_preparation\t100\t\n"
        "controller_after_cache_preparation\t101\tafterok:100\n"
        "fixed_simulation\t200\t\n"
        "controller_after_fixed_simulation\t201\tafterok:200\n"
        "fixed_simulation_recovery_001\t301\t\n",
        encoding="utf-8",
    )
    audit = {
        "schema_version": 1,
        "status": "incomplete",
        "stage": "fixed_simulation",
        "task_count": 800,
        "invalid_indices": [4, 5, 6, 799],
        "reasons": {"4": "missing manifest"},
        "recovery_key": "fixed_simulation_recovery_001",
        "worker_job_id": "301",
    }
    (tmp_path / "fixed_simulation_recovery_001.audit.json").write_text(
        json.dumps(audit), encoding="utf-8"
    )
    commands: list[list[str]] = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="302\n")

    result = recover_v3_stage(
        profile=SimpleNamespace(),
        stage="fixed_simulation",
        failed_controller_job_id="201",
        receipt_path=receipt,
        profile_path=tmp_path / "profile.json",
        worker_script=tmp_path / "worker.slurm",
        controller_script=tmp_path / "controller.slurm",
        log_root=tmp_path / "logs",
        python_bin="python",
        audit_function=lambda _profile, _stage: {
            "stage": "fixed_simulation",
            "invalid_indices": [4, 5, 6, 799],
            "reasons": {"4": "missing manifest"},
        },
        command_runner=run,
    )
    assert result["status"] == "recovery_controller_attached"
    assert result["recovery_key"] == "fixed_simulation_recovery_001"
    assert len(commands) == 1
    assert "--dependency=afterok:301" in commands[0]
    rows = receipt.read_text(encoding="utf-8")
    assert "fixed_simulation_recovery_002" not in rows
    assert (
        "controller_recovery_001_after_fixed_simulation\t302\tafterok:301"
        in rows
    )


def test_v3_recovery_resumes_missing_validation_job_without_duplicate_array(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    receipt.write_text(
        "stage\tjob_id\tdependency\n"
        "fixed_simulation\t200\t\n"
        "native_extraction\t210\t\n"
        "final_validation\t211\tafterok:210\n"
        "native_extraction_recovery_001\t301\t\n",
        encoding="utf-8",
    )
    audit = {
        "schema_version": 1,
        "status": "incomplete",
        "stage": "native_extraction",
        "task_count": 800,
        "invalid_indices": [4, 5, 6, 799],
        "reasons": {"4": "missing extraction"},
        "recovery_key": "native_extraction_recovery_001",
        "worker_job_id": None,
    }
    (tmp_path / "native_extraction_recovery_001.audit.json").write_text(
        json.dumps(audit), encoding="utf-8"
    )
    commands: list[list[str]] = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="302\n")

    result = recover_v3_stage(
        profile=SimpleNamespace(),
        stage="native_extraction",
        failed_controller_job_id=None,
        receipt_path=receipt,
        profile_path=tmp_path / "profile.json",
        worker_script=tmp_path / "worker.slurm",
        controller_script=tmp_path / "controller.slurm",
        log_root=tmp_path / "logs",
        python_bin="python",
        audit_function=lambda _profile, _stage: {
            "stage": "native_extraction",
            "invalid_indices": [4, 5, 6, 799],
            "reasons": {"4": "missing extraction"},
        },
        command_runner=run,
    )
    assert result["status"] == "recovery_wave_resumed"
    assert result["recovery_key"] == "native_extraction_recovery_001"
    assert len(commands) == 1
    assert "--dependency=afterok:301" in commands[0]
    rows = receipt.read_text(encoding="utf-8")
    assert "native_extraction_recovery_002" not in rows
    assert "final_validation_recovery_001\t302\tafterok:301" in rows


def test_v3_cli_exposes_guarded_production_actions() -> None:
    parser = build_parser()
    stage = parser.parse_args(
        [
            "v3-fixed",
            "run-stage",
            "--profile",
            "/profile.json",
            "--stage",
            "fixed_simulation",
            "--task-index",
            "799",
        ]
    )
    assert (stage.command, stage.v3_command, stage.task_index) == (
        "v3-fixed",
        "run-stage",
        799,
    )
    recovery = parser.parse_args(
        [
            "v3-fixed",
            "resume",
            "--profile",
            "/profile.json",
            "--receipt",
            "/receipt.tsv",
            "--log-root",
            "/logs",
            "--recover-stage",
            "fixed_simulation",
            "--failed-controller-job-id",
            "123",
        ]
    )
    assert recovery.recover_stage == "fixed_simulation"


def test_v3_slurm_scripts_preserve_exact_runtime_and_bounded_retry() -> None:
    root = Path(__file__).resolve().parents[1] / "v3_fixed_hpc"
    submit = (root / "submit.sh").read_text(encoding="utf-8")
    worker = (root / "worker.slurm").read_text(encoding="utf-8")
    controller = (root / "controller.slurm").read_text(encoding="utf-8")
    assert "SimNIBS/3.2.6-foss-2023a" in submit
    assert "submit-full-800-fixed" in submit
    assert "activate_compat.sh" in submit
    assert "V3_FIXED_STAGE" in worker
    assert "V3_FIXED_ALLOW_INVALID_RECOVERY" in worker
    assert "SLURM_RESTART_COUNT" in worker
    assert "scontrol requeue" in worker
    assert "activate_compat.sh" in worker
    assert "--open-mode=append" in worker
    assert "V3_FIXED_COMPLETED_WAVE" in controller
    assert "activate_compat.sh" in controller
    assert "matlab" not in (submit + worker + controller).casefold()


def _write_v3_preflight_fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, object]]:
    dataset = tmp_path / "dataset"
    metrics, remesh_geometry = _write_full_source_inventory(dataset)
    metrics = [
        {
            **row,
            "roi_mean_v_per_m": float(row["repeat"]),
            "roi_p95_v_per_m": float(row["repeat"]),
            "achieved_roi_volume_mm3": 100.0,
            "finite_volume_mm3": 100.0,
            "finite_volume_fraction": 1.0,
        }
        for row in metrics
    ]
    consolidation = dataset / "_consolidation" / "complete.json"
    consolidation.parent.mkdir(parents=True)
    consolidation.write_text('{"status":"complete"}\n', encoding="utf-8")
    selection_root = tmp_path / "selection"
    selection_root.mkdir()
    table_records: dict[str, dict[str, object]] = {}
    selection_tables: dict[str, str] = {}
    for target in TARGETS:
        path = selection_root / f"{target}.csv"
        rows = [row for row in metrics if row["target"] == target]
        write_metric_table(path, rows)
        key = f"{target}/remesh/ti_target"
        table_records[key] = {
            "path": path.name,
            "rows": 400,
            "sha256": _sha256(path),
        }
        selection_tables[target] = str(path)
    geometry = [
        *remesh_geometry,
        *[{**row, "condition": "fixed_mesh"} for row in remesh_geometry],
    ]
    geometry_path = selection_root / "geometry_audit.csv"
    write_metric_table(geometry_path, geometry)
    selection_receipt = selection_root / "receipt.json"
    selection_receipt.write_text(
        json.dumps(
            {
                "status": "complete",
                "workflow": "historical_component_analysis_collection",
                "version": "simnibs326",
                "analysis_version": "simnibs326",
                "simnibs_version": "3.2.6",
                "preliminary": True,
                "source_outputs_modified": False,
                "tables": table_records,
                "geometry_audit": {
                    "path": geometry_path.name,
                    "rows": 3200,
                    "sha256": _sha256(geometry_path),
                },
            }
        ),
        encoding="utf-8",
    )
    payload = _profile_payload(tmp_path)
    payload.update(
        dataset_root=str(dataset),
        dataset_completion_receipt_sha256=_sha256(consolidation),
        selection_receipt=str(selection_receipt),
        selection_receipt_sha256=_sha256(selection_receipt),
        selection_tables=selection_tables,
        geometry_audit_table=str(geometry_path),
    )
    for subject, raw in payload["atlas_paths"].items():
        atlas = Path(str(raw))
        atlas.parent.mkdir(parents=True, exist_ok=True)
        atlas.write_text(f"atlas:{subject}", encoding="utf-8")
        payload["atlas_sha256"][subject] = _sha256(atlas)
    profile_path = tmp_path / "v3_profile.json"
    profile_path.write_text(json.dumps(payload), encoding="utf-8")
    evidence_path = tmp_path / "v3_runtime_evidence.json"
    evidence_path.write_text(
        json.dumps(
            {
                "status": "ready",
                "workflow": "simnibs326_exact_fixed_geometry_v1_runtime_probe",
                "operational_profile": str(profile_path.resolve()),
                "operational_profile_sha256": _sha256(profile_path),
                "code_commit": current_code_commit(),
                "simnibs_module": "SimNIBS/3.2.6-foss-2023a",
                "simnibs_version": "3.2.6",
                "existing_mesh_solver": {"status": "ready"},
                "source_mesh_metadata_probe": {
                    "pair": 1,
                    "conductivity_tags": 3,
                    "electrode_surface_tags": [2101, 2102],
                    "electrode_placement_invoked": False,
                },
                "native_float64_round_trip": True,
                "maximum_envelope_fixture": True,
                "production_solve_invoked": False,
                "source_inventory": {
                    "ti_meshes": 800,
                    "component_meshes": 1600,
                    "source_manifests": 800,
                },
                "available_storage_bytes": 2,
                "required_storage_bytes": 1,
            }
        ),
        encoding="utf-8",
    )
    return profile_path, evidence_path, payload


def test_v3_preflight_hashes_full_scope_and_creates_no_production_root(
    tmp_path: Path,
) -> None:
    profile_path, evidence_path, payload = _write_v3_preflight_fixture(tmp_path)
    scripts = Path(__file__).resolve().parents[1] / "v3_fixed_hpc"
    result = preflight_v3_fixed_campaign(
        profile_path=profile_path,
        evidence_path=evidence_path,
        worker_script=scripts / "worker.slurm",
        controller_script=scripts / "controller.slurm",
    )
    assert result["status"] == "ready"
    assert result["fixed_simulations"] == 800
    assert result["component_solves"] == 1600
    assert result["electrode_placement_invoked"] is False
    for field in ("cache_root", "output_root", "campaign_root", "log_root"):
        assert not Path(str(payload[field])).exists()


def test_v3_profile_builder_hashes_sources_and_writes_outside_new_roots(
    tmp_path: Path,
) -> None:
    source_profile, _evidence, payload = _write_v3_preflight_fixture(tmp_path)
    source_profile.unlink()
    generated = tmp_path / "generated" / "operational_profile.json"
    result = build_v3_fixed_profile_file(
        dataset_root=Path(str(payload["dataset_root"])),
        selection_receipt=Path(str(payload["selection_receipt"])),
        atlas_root=Path(str(next(iter(payload["atlas_paths"].values())))).parent,
        cache_root=Path(str(payload["cache_root"])),
        output_root=Path(str(payload["output_root"])),
        campaign_root=Path(str(payload["campaign_root"])),
        log_root=Path(str(payload["log_root"])),
        profile_output=generated,
    )
    assert result["status"] == "ready"
    assert result["source_inventory"] == {
        "ti_meshes": 800,
        "component_meshes": 1600,
        "source_manifests": 800,
    }
    written = json.loads(generated.read_text(encoding="utf-8"))
    assert written["dataset_completion_receipt_sha256"] == _sha256(
        Path(str(payload["dataset_root"])) / "_consolidation" / "complete.json"
    )
    assert result["profile_sha256"] == _sha256(generated)


def test_v3_runtime_probe_checks_apis_and_round_trip_without_fem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile_path, _evidence_path, payload = _write_v3_preflight_fixture(tmp_path)
    monkeypatch.setitem(
        __import__("sys").modules,
        "simnibs",
        SimpleNamespace(__version__="3.2.6"),
    )

    class Fem:
        @staticmethod
        def tdcs(mesh, cond, currents, electrode_surface_tags):
            raise AssertionError("runtime probe must not run FEM")

        @staticmethod
        def calc_fields(potential, fields, cond):
            raise AssertionError("runtime probe must not calculate fields")

    mesh = SimpleNamespace(
        field={
            "E": SimpleNamespace(
                value=np.asarray([[1.0, 2.0, 3.0]], dtype=np.float64)
            )
        }
    )

    class MeshIO:
        @staticmethod
        def read_msh(_path: str):
            return mesh

        @staticmethod
        def write_msh(_mesh: object, path: str) -> None:
            Path(path).write_text("round trip", encoding="utf-8")

    adapter = SimpleNamespace(
        fem=Fem,
        mesh_io=MeshIO,
        geometry_sha256=lambda _path: "a" * 64,
        solver_metadata=lambda _source, **_kwargs: {
            "pair": 1,
            "conductivity_by_tag": {"1": 0.126, "2": 0.276, "501": 1.4},
            "electrode_surface_tags": [2101, 2102],
            "electrode_placement_invoked": False,
        },
    )
    evidence = tmp_path / "runtime_probe.json"
    result = probe_v3_fixed_runtime(
        profile_path=profile_path,
        evidence_output=evidence,
        required_storage_bytes=1,
        adapter_factory=lambda: adapter,
    )
    assert result["status"] == "ready"
    assert result["production_solve_invoked"] is False
    assert result["native_float64_round_trip"] is True
    assert result["source_inventory"] == {
        "ti_meshes": 800,
        "component_meshes": 1600,
        "source_manifests": 800,
    }
    assert not Path(str(payload["output_root"])).exists()


def _validation_records() -> tuple[list[dict], list[dict], list[dict]]:
    caches: list[dict] = []
    tasks: list[dict] = []
    geometry_rows: list[dict] = []
    for target in TARGETS:
        for subject in CANONICAL_SUBJECTS:
            hashes = {
                "1": hashlib.sha256(f"{subject}:{target}:1".encode()).hexdigest(),
                "2": hashlib.sha256(f"{subject}:{target}:2".encode()).hexdigest(),
            }
            caches.append(
                {
                    "status": "ready",
                    "subject": subject,
                    "target": target,
                    "segmentation_policy": "harmonized_corrected_labels",
                    "segmentation_source_version": "4.0.1_corrected",
                    "source_backend": HARMONIZED_RUNTIME["backend"],
                    "result_fields_removed": True,
                    "pair_specific": True,
                    "geometry_sha256": hashes,
                    "pair_caches": {"1": "pair1.msh", "2": "pair2.msh"},
                }
            )
            for repeat in range(1, 41):
                tasks.append(
                    {
                        "status": "complete",
                        "simnibs_version": "3.2.6",
                        "subject": subject,
                        "target": target,
                        "condition": "fixed_mesh",
                        "repeat": repeat,
                        "geometry_sha256": hashes,
                        "component_field_paths": {
                            "1": f"{subject}-{target}-{repeat}-pair1.msh",
                            "2": f"{subject}-{target}-{repeat}-pair2.msh",
                        },
                        "ti_msh_path": f"{subject}-{target}-{repeat}-TI.msh",
                        "electrode_placement_invoked": False,
                        "events": [
                            {
                                "operation": "existing_mesh_component_solved",
                                "pair": 1,
                            },
                            {
                                "operation": "existing_mesh_component_solved",
                                "pair": 2,
                            },
                            {"operation": "ti_combined"},
                        ],
                    }
                )
                for pair in (1, 2):
                    geometry_rows.append(
                        {
                            "subject": subject,
                            "target": target,
                            "condition": "fixed_mesh",
                            "repeat": repeat,
                            "pair": pair,
                            "geometry_sha256": hashes[str(pair)],
                        }
                    )
    return caches, tasks, geometry_rows


def test_v3_final_validation_requires_exact_fixed_geometry_scope() -> None:
    caches, tasks, geometry = _validation_records()
    receipt = validate_v3_fixed_records(caches, tasks, geometry)
    assert receipt == {
        "status": "complete",
        "fixed_caches": 20,
        "tasks": 800,
        "component_fields": 1600,
        "ti_fields": 800,
        "geometry_rows": 1600,
        "electrode_placement_events": 0,
    }


def test_v3_final_validation_rejects_placement_or_geometry_drift() -> None:
    caches, tasks, geometry = _validation_records()
    tasks[0]["electrode_placement_invoked"] = True
    with pytest.raises(ValueError, match="electrode placement"):
        validate_v3_fixed_records(caches, tasks, geometry)
    caches, tasks, geometry = _validation_records()
    geometry[-1]["geometry_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="invariant"):
        validate_v3_fixed_records(caches, tasks, geometry)


def test_shared_submission_receipt_remains_append_only(tmp_path: Path) -> None:
    receipt = tmp_path / "submitted_job_ids.tsv"
    initialize_submission_receipt(receipt)
    append_receipt_row(receipt, stage="cache_preparation", job_id="123", dependency="")
    with pytest.raises(ValueError, match="already recorded"):
        append_receipt_row(
            receipt,
            stage="cache_preparation",
            job_id="124",
            dependency="",
        )
