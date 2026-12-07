from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ti_current_repair.repeatability_v2.config import CANONICAL_SUBJECTS, TARGETS
from ti_current_repair.repeatability_v2.production_controller import (
    append_receipt_row,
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


def test_v3_profile_rejects_wrong_version_or_cohort(tmp_path: Path) -> None:
    payload = _profile_payload(tmp_path)
    payload["simnibs_version"] = "4.6.0"
    with pytest.raises(ValueError, match="3.2.6"):
        V3FixedProfile.from_mapping(payload)
    payload = _profile_payload(tmp_path)
    payload["subjects"] = list(CANONICAL_SUBJECTS[:-1])
    with pytest.raises(ValueError, match="canonical cohort"):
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
    tetra_tags = (1, 1, 2, 501)
    tags = np.asarray((*tetra_tags, *surface_tags), dtype=np.int64)
    element_types = np.asarray(
        (*(4 for _ in tetra_tags), *(2 for _ in surface_tags)), dtype=np.int64
    )
    mesh = SimpleNamespace(
        elm=SimpleNamespace(tag1=tags, elm_type=element_types),
    )
    values = (
        np.asarray(
            [0.126, 0.126, 0.276, 1.4, *(0.0 for _ in surface_tags)],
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
            self.cond = [
                SimpleNamespace(name="WM", value=999.0),
                SimpleNamespace(name="GM", value=999.0),
                SimpleNamespace(name="CSF", value=999.0),
                SimpleNamespace(name="Skull", value=999.0),
                SimpleNamespace(name="Scalp", value=999.0),
                SimpleNamespace(name="Eye", value=999.0),
                SimpleNamespace(name="Muscle", value=999.0),
                SimpleNamespace(name="Saline", value=999.0),
            ]

        def cond2elmdata(self, source_mesh):
            assert source_mesh is mesh
            assert self.mesh is mesh
            assert {item.name: item.value for item in self.cond} == {
                "WM": 0.126,
                "GM": 0.276,
                "CSF": 1.65,
                "Skull": 0.01,
                "Scalp": 0.465,
                "Eye": 0.5,
                "Muscle": 0.16,
                "Saline": 1.4,
            }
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
        "conductivity_by_tag": {"1": 0.126, "2": 0.276, "501": 1.4},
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
            [0.126, 0.127, 0.276, 1.4, 0.0, 0.0, 0.0], dtype=np.float64
        )
    elif damage == "missing_surface":
        surface_tags = (2101, 1501)
    elif damage == "non_float64":
        values = np.asarray(
            [0.126, 0.126, 0.276, 1.4, 0.0, 0.0, 0.0], dtype=np.float32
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
