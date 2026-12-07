from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ti_current_repair.repeatability_v2.cache import (
    prepare_pair_caches,
    select_representative_repeat,
)
from ti_current_repair.repeatability_v2.execution import (
    ExistingHeadTask,
    SimulationTask,
    SourceInputs,
    run_existing_head_task,
    run_fixed_task,
    run_remesh_task,
)
from ti_current_repair.repeatability_v2.simnibs_adapter import (
    CorrectedCharmHeadBuilder,
    FixedLabelMeshBuilder,
    SimNIBS46Adapter,
    SimNIBS46RemeshAdapter,
)
from ti_current_repair.repeatability_v2.scaffold import prepare_subject_scaffold
from ti_current_repair.repeatability_v2 import worker


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeAdapter:
    version = "4.6.0"

    def rebuild_head(self, segmentation: Path, output: Path) -> Path:
        return _write(output, f"head:{_sha(segmentation)}")

    def construct_electrode_geometry(
        self, head_mesh: Path, *, pair: int, target: str, output: Path, seed: int | None
    ) -> Path:
        assert seed is None
        return _write(output, f"geometry:{head_mesh.read_text()}:{target}:pair{pair}")

    def solve_component(self, geometry: Path, output: Path) -> Path:
        return _write(output, f"field:{geometry.read_text()}")

    def geometry_metadata(self, pair: int) -> dict[str, object]:
        return {
            "pair": pair,
            "currents_a": [0.001, -0.001],
            "conductivity_by_tag": {"2": 0.275, "100": 1.4},
            "electrode_surface_tags": [1000 + pair * 2 + 3, 1000 + pair * 2 + 4],
            "electrode_names": ["F8", "P7"] if pair == 1 else ["F7", "P8"],
            "solver_options": "-ksp_type cg",
            "n_workers": 8,
        }

    def solve_existing_mesh(self, geometry: Path, output: Path, metadata: dict) -> Path:
        return _write(output, f"fixed-field:{geometry.read_text()}:{metadata['pair']}")

    def combine_ti(self, pair1: Path, pair2: Path, output: Path) -> Path:
        return _write(output, f"ti:{pair1.read_text()}:{pair2.read_text()}")

    def geometry_sha256(self, path: Path) -> str:
        text = path.read_text(encoding="utf-8")
        text = text.removeprefix("field:").removeprefix("fixed-field:")
        return hashlib.sha256(text.split(":1")[0].encode()).hexdigest()

    def strip_result_fields(self, source: Path, output: Path) -> Path:
        text = source.read_text(encoding="utf-8").removeprefix("field:")
        return _write(output, text)


class ScaffoldBoundFakeAdapter(FakeAdapter):
    def __init__(self, scaffold_hash: str) -> None:
        self.scaffold_hash = scaffold_hash

    def head_mesh_metadata(self) -> dict[str, object]:
        return {
            "meshing_backend": "meshmesh",
            "scaffold_manifest": "/campaign/scaffold_manifest.json",
            "scaffold_manifest_sha256": self.scaffold_hash,
        }


def _inputs(tmp_path: Path) -> SourceInputs:
    return SourceInputs(
        corrected_segmentation=_write(tmp_path / "seg.nii.gz", "segmentation"),
        atlas=_write(tmp_path / "atlas.nii.gz", "atlas"),
        targets_csv=_write(tmp_path / "targets.csv", "targets"),
    )


def test_remesh_rebuilds_head_and_both_electrode_geometries_unseeded(
    tmp_path: Path,
) -> None:
    inputs = _inputs(tmp_path)
    before = {path: _sha(path) for path in inputs.paths}
    task = SimulationTask(
        subject="sub-CC110174", target="left_hippocampus", condition="remesh", repeat=1
    )

    manifest = run_remesh_task(
        task=task,
        inputs=inputs,
        expected_hashes=before,
        output_root=tmp_path / "v2-output",
        adapter=FakeAdapter(),
    )

    assert [event["operation"] for event in manifest["events"]] == [
        "head_mesh_rebuilt",
        "electrode_geometry_constructed",
        "component_solved",
        "electrode_geometry_constructed",
        "component_solved",
        "ti_combined",
    ]
    electrode_events = [
        event
        for event in manifest["events"]
        if event["operation"] == "electrode_geometry_constructed"
    ]
    assert [event["pair"] for event in electrode_events] == [1, 2]
    assert all(event["seed"] is None for event in electrode_events)
    assert manifest["nifti_role"] == "not_generated_authoritative_stage"
    assert manifest["segmentation_policy"] == "reuse_approved_corrected_maps"
    assert manifest["segmentation_source_version"] == "4.0.1"
    assert manifest["currents_a"] == {
        "1": [0.001, -0.001],
        "2": [0.001, -0.001],
    }
    assert manifest["electrode_surface_tags"] == {
        "1": [1005, 1006],
        "2": [1007, 1008],
    }
    assert manifest["electrode_names"]["1"] == ["F8", "P7"]
    assert {path: _sha(path) for path in inputs.paths} == before


def test_remesh_recomputes_when_scaffold_contract_changes(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    expected_hashes = {path: _sha(path) for path in inputs.paths}
    task = SimulationTask(
        subject="sub-CC110174",
        target="left_hippocampus",
        condition="remesh",
        repeat=1,
    )
    output_root = tmp_path / "v2-output"

    original = run_remesh_task(
        task=task,
        inputs=inputs,
        expected_hashes=expected_hashes,
        output_root=output_root,
        adapter=ScaffoldBoundFakeAdapter("1" * 64),
    )
    replacement = run_remesh_task(
        task=task,
        inputs=inputs,
        expected_hashes=expected_hashes,
        output_root=output_root,
        adapter=ScaffoldBoundFakeAdapter("2" * 64),
    )
    resumed = run_remesh_task(
        task=task,
        inputs=inputs,
        expected_hashes=expected_hashes,
        output_root=output_root,
        adapter=ScaffoldBoundFakeAdapter("2" * 64),
    )

    assert original["attempt"] == 1
    assert replacement["attempt"] == 2
    assert replacement.get("resumed_valid_output") is None
    assert replacement["head_mesh_provenance"]["scaffold_manifest_sha256"] == ("2" * 64)
    assert resumed["attempt"] == 2
    assert resumed["resumed_valid_output"] is True
    task_root = (
        output_root / task.subject / task.target / task.condition / task.repeat_tag
    )
    assert (task_root / "attempts/attempt_001/TI.msh").is_file()
    assert (task_root / "attempts/attempt_002/TI.msh").is_file()


def test_remesh_retry_preserves_failed_attempt_and_promotes_only_success(
    tmp_path: Path,
) -> None:
    class FailOnceAdapter(FakeAdapter):
        failures = 0

        def solve_component(self, geometry: Path, output: Path) -> Path:
            result = super().solve_component(geometry, output)
            if self.failures == 0:
                self.failures += 1
                raise RuntimeError("injected remesh failure")
            return result

    inputs = _inputs(tmp_path)
    task = SimulationTask(
        subject="sub-CC110174",
        target="left_hippocampus",
        condition="remesh",
        repeat=1,
    )
    output_root = tmp_path / "v2-output"
    kwargs = {
        "task": task,
        "inputs": inputs,
        "expected_hashes": {path: _sha(path) for path in inputs.paths},
        "output_root": output_root,
        "adapter": FailOnceAdapter(),
    }

    with pytest.raises(RuntimeError, match="injected remesh failure"):
        run_remesh_task(**kwargs)
    task_root = (
        output_root / task.subject / task.target / task.condition / task.repeat_tag
    )
    assert (task_root / "attempts/attempt_001/pair1_field.msh").is_file()
    assert not (task_root / "task_manifest.json").exists()

    manifest = run_remesh_task(**kwargs)
    assert manifest["attempt"] == 2
    assert all(
        Path(record["path"]).is_relative_to(task_root / "attempts/attempt_002")
        for record in manifest["outputs"]
    )


def test_existing_head_task_reuses_source_mesh_and_records_provenance(
    tmp_path: Path,
) -> None:
    mesh = _write(tmp_path / "source" / "head.msh", "source-head")
    atlas = _write(tmp_path / "source" / "atlas.nii.gz", "atlas")
    cap = _write(tmp_path / "source" / "cap.csv", "cap")
    before = {path: _sha(path) for path in (mesh, atlas, cap)}
    adapter = FakeAdapter()
    adapter.version = "4.0.1"
    task = ExistingHeadTask(
        subject="sub-CC110174",
        target="left_hippocampus",
        condition="uncorrected_segmentation_mesh",
        repeat=1,
        repeat_tag="seg_001",
    )

    manifest = run_existing_head_task(
        task=task,
        head_mesh=mesh,
        expected_mesh_sha256=before[mesh],
        source_inputs={atlas: before[atlas], cap: before[cap]},
        task_root=tmp_path / "output" / "task",
        adapter=adapter,
        expected_version="4.0.1",
        input_provenance={"eeg_cap_path": str(cap), "atlas_path": str(atlas)},
    )

    assert manifest["status"] == "complete"
    assert (
        manifest["head_mesh_policy"] == "reuse_prevalidated_segmentation_specific_mesh"
    )
    assert manifest["electrode_mesh_policy"] == "rebuild_unseeded_once_per_pair"
    assert manifest["source_head_mesh_path"] == str(mesh.resolve())
    assert manifest["source_head_mesh_sha256"] == before[mesh]
    assert manifest["simnibs_version"] == "4.0.1"
    assert [event["operation"] for event in manifest["events"]] == [
        "source_head_mesh_verified",
        "electrode_geometry_constructed",
        "component_solved",
        "electrode_geometry_constructed",
        "component_solved",
        "ti_combined",
    ]
    assert {path: _sha(path) for path in (mesh, atlas, cap)} == before
    assert not (tmp_path / "output" / "task" / "head.msh").exists()

    resumed = run_existing_head_task(
        task=task,
        head_mesh=mesh,
        expected_mesh_sha256=before[mesh],
        source_inputs={atlas: before[atlas], cap: before[cap]},
        task_root=tmp_path / "output" / "task",
        adapter=adapter,
        expected_version="4.0.1",
        input_provenance={"eeg_cap_path": str(cap), "atlas_path": str(atlas)},
    )
    assert resumed["resumed_valid_output"] is True


def test_existing_head_task_rejects_stale_source_before_creating_output(
    tmp_path: Path,
) -> None:
    mesh = _write(tmp_path / "source" / "head.msh", "source-head")
    expected = _sha(mesh)
    mesh.write_text("changed", encoding="utf-8")
    adapter = FakeAdapter()
    adapter.version = "4.0.1"
    task_root = tmp_path / "output" / "task"
    with pytest.raises(ValueError, match="head mesh hash mismatch"):
        run_existing_head_task(
            task=ExistingHeadTask(
                subject="sub-CC110174",
                target="right_m1",
                condition="uncorrected_segmentation_mesh",
                repeat=1,
                repeat_tag="seg_001",
            ),
            head_mesh=mesh,
            expected_mesh_sha256=expected,
            source_inputs={},
            task_root=task_root,
            adapter=adapter,
            expected_version="4.0.1",
            input_provenance={},
        )
    assert not task_root.exists()


def test_existing_head_task_preserves_failed_attempt_and_retries_safely(
    tmp_path: Path,
) -> None:
    mesh = _write(tmp_path / "source" / "head.msh", "source-head")
    adapter = FakeAdapter()
    adapter.version = "4.0.1"
    original_combine = adapter.combine_ti
    attempts = 0

    def fail_once(pair1: Path, pair2: Path, output: Path) -> Path:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("injected solver failure")
        return original_combine(pair1, pair2, output)

    adapter.combine_ti = fail_once
    task_root = tmp_path / "output" / "task"
    kwargs = {
        "task": ExistingHeadTask(
            subject="sub-CC110174",
            target="right_m1",
            condition="uncorrected_segmentation_mesh",
            repeat=1,
            repeat_tag="seg_001",
        ),
        "head_mesh": mesh,
        "expected_mesh_sha256": _sha(mesh),
        "source_inputs": {},
        "task_root": task_root,
        "adapter": adapter,
        "expected_version": "4.0.1",
        "input_provenance": {},
    }

    with pytest.raises(RuntimeError, match="injected solver failure"):
        run_existing_head_task(**kwargs)
    assert not (task_root / "task_manifest.json").exists()
    assert (task_root / "attempts/attempt_001/pair1_field.msh").is_file()

    manifest = run_existing_head_task(**kwargs)
    assert manifest["status"] == "complete"
    assert manifest["attempt"] == 2
    assert (task_root / "attempts/attempt_001").is_dir()
    assert (task_root / "attempts/attempt_002/TI.msh").is_file()
    assert all(
        Path(record["path"]).is_relative_to(task_root / "attempts/attempt_002")
        for record in manifest["outputs"]
    )


def test_median_repeat_selection_uses_nearest_value_then_lowest_repeat() -> None:
    rows = [
        {"repeat": 1, "roi_median_v_per_m": 1.0},
        {"repeat": 2, "roi_median_v_per_m": 3.0},
        {"repeat": 3, "roi_median_v_per_m": 5.0},
        {"repeat": 4, "roi_median_v_per_m": 7.0},
    ]
    selected = select_representative_repeat(rows)
    assert selected["repeat"] == 2


def test_pair_caches_are_separate_immutable_and_fixed_runs_never_place_electrodes(
    tmp_path: Path,
) -> None:
    adapter = FakeAdapter()
    pair1 = _write(tmp_path / "remesh" / "pair1.msh", "field:geometry-pair1")
    pair2 = _write(tmp_path / "remesh" / "pair2.msh", "field:geometry-pair2")
    manifest = {
        "segmentation_policy": "reuse_approved_corrected_maps",
        "segmentation_source_version": "4.0.1",
        "subject": "sub-CC110174",
        "target": "left_hippocampus",
        "repeat": 7,
        "component_geometry_paths": {"1": str(pair1), "2": str(pair2)},
        "currents_a": {"1": [0.001, -0.001], "2": [0.001, -0.001]},
        "conductivity_by_tag": {"2": 0.275, "100": 1.4},
        "electrode_surface_tags": {"1": [1005, 1006], "2": [1007, 1008]},
        "solver_options": "-ksp_type cg",
    }
    cache = prepare_pair_caches(
        remesh_manifest=manifest,
        cache_root=tmp_path / "cache",
        adapter=adapter,
    )

    assert cache["pair_caches"]["1"] != cache["pair_caches"]["2"]
    for path in map(Path, cache["pair_caches"].values()):
        assert path.is_file()
        assert path.stat().st_mode & 0o222 == 0

    fixed = run_fixed_task(
        task=SimulationTask(
            subject="sub-CC110174",
            target="left_hippocampus",
            condition="fixed_mesh",
            repeat=2,
        ),
        cache_manifest=Path(cache["manifest_path"]),
        output_root=tmp_path / "fixed-output",
        adapter=adapter,
        expected_segmentation_policy="reuse_approved_corrected_maps",
        expected_segmentation_source_version="4.0.1",
    )
    assert fixed["electrode_placement_invoked"] is False
    assert fixed["segmentation_policy"] == "reuse_approved_corrected_maps"
    assert fixed["segmentation_source_version"] == "4.0.1"
    assert [event["operation"] for event in fixed["events"]] == [
        "existing_mesh_component_solved",
        "existing_mesh_component_solved",
        "ti_combined",
    ]
    assert fixed["geometry_sha256"] == cache["geometry_sha256"]


def test_fixed_retry_preserves_failed_attempt_and_promotes_only_success(
    tmp_path: Path,
) -> None:
    class FailOnceAdapter(FakeAdapter):
        failures = 0

        def solve_existing_mesh(
            self, geometry: Path, output: Path, metadata: dict
        ) -> Path:
            result = super().solve_existing_mesh(geometry, output, metadata)
            if self.failures == 0:
                self.failures += 1
                raise RuntimeError("injected fixed failure")
            return result

    source_adapter = FakeAdapter()
    pair1 = _write(tmp_path / "remesh" / "pair1.msh", "field:geometry-pair1")
    pair2 = _write(tmp_path / "remesh" / "pair2.msh", "field:geometry-pair2")
    cache = prepare_pair_caches(
        remesh_manifest={
            "segmentation_policy": "reuse_approved_corrected_maps",
            "segmentation_source_version": "4.0.1",
            "subject": "sub-CC110174",
            "target": "right_m1",
            "repeat": 3,
            "component_geometry_paths": {"1": str(pair1), "2": str(pair2)},
            "currents_a": {"1": [0.001, -0.001], "2": [0.001, -0.001]},
            "conductivity_by_tag": {"2": 0.275, "100": 1.4},
            "electrode_surface_tags": {"1": [1005, 1006], "2": [1007, 1008]},
            "solver_options": "-ksp_type cg",
        },
        cache_root=tmp_path / "cache",
        adapter=source_adapter,
    )
    task = SimulationTask("sub-CC110174", "right_m1", "fixed_mesh", 1)
    output_root = tmp_path / "fixed-output"
    kwargs = {
        "task": task,
        "cache_manifest": Path(cache["manifest_path"]),
        "output_root": output_root,
        "adapter": FailOnceAdapter(),
        "expected_segmentation_policy": "reuse_approved_corrected_maps",
        "expected_segmentation_source_version": "4.0.1",
    }

    with pytest.raises(RuntimeError, match="injected fixed failure"):
        run_fixed_task(**kwargs)
    task_root = (
        output_root / task.subject / task.target / task.condition / task.repeat_tag
    )
    assert (task_root / "attempts/attempt_001/pair1_field.msh").is_file()
    assert not (task_root / "task_manifest.json").exists()

    manifest = run_fixed_task(**kwargs)
    assert manifest["attempt"] == 2
    assert all(
        Path(record["path"]).is_relative_to(task_root / "attempts/attempt_002")
        for record in manifest["outputs"]
    )


def test_fixed_invalid_manifest_recovery_is_explicit_and_preserves_prior_record(
    tmp_path: Path,
) -> None:
    adapter = FakeAdapter()
    pair1 = _write(tmp_path / "remesh" / "pair1.msh", "field:geometry-pair1")
    pair2 = _write(tmp_path / "remesh" / "pair2.msh", "field:geometry-pair2")
    cache = prepare_pair_caches(
        remesh_manifest={
            "segmentation_policy": "reuse_approved_corrected_maps",
            "segmentation_source_version": "4.0.1",
            "subject": "sub-CC110174",
            "target": "right_m1",
            "repeat": 3,
            "component_geometry_paths": {"1": str(pair1), "2": str(pair2)},
            "currents_a": {"1": [0.001, -0.001], "2": [0.001, -0.001]},
            "conductivity_by_tag": {"2": 0.275, "100": 1.4},
            "electrode_surface_tags": {"1": [1005, 1006], "2": [1007, 1008]},
            "solver_options": "-ksp_type cg",
        },
        cache_root=tmp_path / "cache",
        adapter=adapter,
    )
    task = SimulationTask("sub-CC110174", "right_m1", "fixed_mesh", 1)
    common = {
        "task": task,
        "cache_manifest": Path(cache["manifest_path"]),
        "output_root": tmp_path / "fixed-output",
        "adapter": adapter,
        "expected_segmentation_policy": "reuse_approved_corrected_maps",
        "expected_segmentation_source_version": "4.0.1",
    }
    first = run_fixed_task(**common)
    Path(first["component_field_paths"]["1"]).write_text(
        "corrupt", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="unexpected incomplete task output"):
        run_fixed_task(**common)

    recovered = run_fixed_task(
        **common,
        allow_invalid_manifest_recovery=True,
    )
    task_root = (
        common["output_root"]
        / task.subject
        / task.target
        / task.condition
        / task.repeat_tag
    )
    assert recovered["attempt"] == 2
    assert (
        task_root / "attempts/attempt_002/superseded_task_manifest.json"
    ).is_file()
    assert (task_root / "attempts/attempt_001").is_dir()


def test_simnibs46_adapter_calls_existing_mesh_fem_tdcs_contract(
    tmp_path: Path,
) -> None:
    calls: list[tuple] = []

    class Elements:
        tag1 = np.asarray([2, 100, 1005, 1006], dtype=np.int64)

    class Mesh:
        elm = Elements()

    class ElementData:
        def __init__(self, value, name, mesh):
            self.value = np.asarray(value)
            self.name = name
            self.mesh = mesh

    class MeshIO:
        @staticmethod
        def read_msh(path: str):
            return Mesh()

        @staticmethod
        def write_msh(mesh, path: str) -> None:
            _write(Path(path), "solved")

    MeshIO.ElementData = ElementData

    class Fem:
        @staticmethod
        def tdcs(mesh, cond, currents, electrode_surface_tags, **kwargs):
            calls.append((mesh, cond, currents, electrode_surface_tags, kwargs))
            return "potential"

        @staticmethod
        def calc_fields(potential, fields, **kwargs):
            assert potential == "potential"
            assert fields == "E"
            return Mesh()

    geometry = _write(tmp_path / "pair1-cache.msh", "geometry")
    output = tmp_path / "pair1-result.msh"
    adapter = SimNIBS46Adapter(fem_module=Fem, mesh_io_module=MeshIO)
    adapter.solve_existing_mesh(
        geometry,
        output,
        {
            "pair": 1,
            "currents_a": [0.001, -0.001],
            "conductivity_by_tag": {"2": 0.275, "100": 1.4},
            "electrode_surface_tags": [1005, 1006],
            "solver_options": "-ksp_type cg",
            "n_workers": 8,
        },
    )

    assert output.read_text(encoding="utf-8") == "solved"
    assert len(calls) == 1
    _, cond, currents, tags, kwargs = calls[0]
    assert cond.value.tolist() == [0.275, 1.4, 0.0, 0.0]
    assert currents == [0.001, -0.001]
    assert tags == [1005, 1006]
    assert kwargs == {
        "n_workers": 8,
        "units": "mm",
        "solver_options": "-ksp_type cg",
    }


def test_simnibs46_adapter_combines_when_only_nonbrain_geometry_changes(
    tmp_path: Path,
) -> None:
    crop_tags: list[tuple[int, ...]] = []

    class Elements:
        def __init__(self, connectivity: np.ndarray) -> None:
            self.elm_type = np.asarray([4, 4], dtype=np.int64)
            self.node_number_list = connectivity
            self.tag1 = np.asarray([2, 5], dtype=np.int64)
            self.tag2 = np.asarray([2, 5], dtype=np.int64)

    class Data:
        def __init__(self, values: np.ndarray) -> None:
            self.value = values

    class HeadMesh:
        def __init__(
            self,
            nodes: np.ndarray,
            connectivity: np.ndarray,
            values: np.ndarray,
        ) -> None:
            self.nodes = SimpleNamespace(node_coord=nodes)
            self.elm = Elements(connectivity)
            self.field = {"E": Data(values)}
            self.elmdata = [self.field["E"]]
            self.nodedata = []

        def add_element_field(self, values: np.ndarray, name: str) -> None:
            self.field[name] = Data(np.asarray(values, dtype=np.float64))

    class AugmentedMesh:
        def __init__(self, head: HeadMesh) -> None:
            self.head = head

        def crop_mesh(self, *, tags):
            crop_tags.append(tuple(int(value) for value in tags))
            return self.head

    first_nodes = np.asarray(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]],
        dtype=np.float64,
    )
    second_nodes = first_nodes.copy()
    second_nodes[4] = [1.25, 1.0, 1.0]
    first_connectivity = np.asarray([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=np.int64)
    second_connectivity = np.asarray([[1, 2, 3, 4], [1, 3, 4, 5]], dtype=np.int64)
    first = AugmentedMesh(
        HeadMesh(
            first_nodes,
            first_connectivity,
            np.asarray([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64),
        )
    )
    second = AugmentedMesh(
        HeadMesh(
            second_nodes,
            second_connectivity,
            np.asarray([[0.0, 2.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float64),
        )
    )

    class MeshIO:
        written = None

        @staticmethod
        def read_msh(path: str):
            return first if path.endswith("pair1.msh") else second

        @classmethod
        def write_msh(cls, mesh, path: str) -> None:
            cls.written = mesh
            _write(Path(path), "ti")

    adapter = SimNIBS46Adapter(
        fem_module=SimpleNamespace(),
        mesh_io_module=MeshIO,
        ti_function=lambda e1, e2: np.linalg.norm(e1 + e2, axis=1),
    )
    output = tmp_path / "TI.msh"
    adapter.combine_ti(
        _write(tmp_path / "pair1.msh", "pair1-with-electrodes"),
        _write(tmp_path / "pair2.msh", "pair2-with-different-electrodes"),
        output,
    )

    assert output.is_file()
    assert len(crop_tags) == 2
    assert 2 in crop_tags[0] and 100 not in crop_tags[0]
    assert MeshIO.written.field["TImax"].value == pytest.approx(
        [np.sqrt(5.0), np.sqrt(13.0)]
    )


def test_simnibs46_adapter_rejects_misaligned_brain_nodes(tmp_path: Path) -> None:
    class Elements:
        elm_type = np.asarray([4], dtype=np.int64)
        node_number_list = np.asarray([[1, 2, 3, 4]], dtype=np.int64)
        tag1 = np.asarray([2], dtype=np.int64)
        tag2 = np.asarray([2], dtype=np.int64)

    class Data:
        value = np.asarray([[1.0, 0.0, 0.0]], dtype=np.float64)

    class HeadMesh:
        def __init__(self, nodes: np.ndarray) -> None:
            self.nodes = SimpleNamespace(node_coord=nodes)
            self.elm = Elements()
            self.field = {"E": Data()}

    class AugmentedMesh:
        def __init__(self, nodes: np.ndarray) -> None:
            self.head = HeadMesh(nodes)

        def crop_mesh(self, *, tags):
            return self.head

    first_nodes = np.asarray(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64
    )
    second_nodes = first_nodes.copy()
    second_nodes[0] = [0.1, 0.0, 0.0]
    first = AugmentedMesh(first_nodes)
    second = AugmentedMesh(second_nodes)

    class MeshIO:
        @staticmethod
        def read_msh(path: str):
            return first if path.endswith("pair1.msh") else second

    adapter = SimNIBS46Adapter(
        fem_module=SimpleNamespace(),
        mesh_io_module=MeshIO,
        ti_function=lambda e1, e2: np.linalg.norm(e1 + e2, axis=1),
    )
    with pytest.raises(ValueError, match="brain-volume node geometry"):
        adapter.combine_ti(
            _write(tmp_path / "pair1.msh", "pair1"),
            _write(tmp_path / "pair2.msh", "pair2"),
            tmp_path / "TI.msh",
        )


def test_simnibs46_adapter_rejects_misaligned_brain_connectivity(
    tmp_path: Path,
) -> None:
    class Elements:
        elm_type = np.asarray([4], dtype=np.int64)
        tag1 = np.asarray([2], dtype=np.int64)
        tag2 = np.asarray([2], dtype=np.int64)

        def __init__(self, connectivity: np.ndarray) -> None:
            self.node_number_list = connectivity

    class Data:
        value = np.asarray([[1.0, 0.0, 0.0]], dtype=np.float64)

    class HeadMesh:
        def __init__(self, connectivity: np.ndarray) -> None:
            self.nodes = SimpleNamespace(
                node_coord=np.asarray(
                    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]],
                    dtype=np.float64,
                )
            )
            self.elm = Elements(connectivity)
            self.field = {"E": Data()}

    class AugmentedMesh:
        def __init__(self, connectivity: np.ndarray) -> None:
            self.head = HeadMesh(connectivity)

        def crop_mesh(self, *, tags):
            return self.head

    first = AugmentedMesh(np.asarray([[1, 2, 3, 4]], dtype=np.int64))
    second = AugmentedMesh(np.asarray([[1, 2, 3, 5]], dtype=np.int64))

    class MeshIO:
        @staticmethod
        def read_msh(path: str):
            return first if path.endswith("pair1.msh") else second

    adapter = SimNIBS46Adapter(
        fem_module=SimpleNamespace(),
        mesh_io_module=MeshIO,
        ti_function=lambda e1, e2: np.linalg.norm(e1 + e2, axis=1),
    )
    with pytest.raises(ValueError, match="brain-volume element connectivity"):
        adapter.combine_ti(
            _write(tmp_path / "pair1.msh", "pair1"),
            _write(tmp_path / "pair2.msh", "pair2"),
            tmp_path / "TI.msh",
        )


def test_remesh_adapter_serializes_tetra_conductivity_not_mixed_surface_values(
    tmp_path: Path,
) -> None:
    placements: list[tuple[str, str]] = []

    class Elements:
        tag1 = np.asarray([2, 100, 1005, 1005, 1006], dtype=np.int64)
        tag2 = tag1.copy()
        elm_type = np.asarray([4, 4, 2, 2, 2], dtype=np.int64)
        node_number_list = np.asarray(
            [
                [1, 2, 3, 4],
                [2, 3, 4, 5],
                [1, 2, 3, -1],
                [2, 3, 4, -1],
                [1, 3, 4, -1],
            ],
            dtype=np.int64,
        )

    class Nodes:
        node_coord = np.asarray(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]],
            dtype=np.float64,
        )

    class Mesh:
        elm = Elements()
        nodes = Nodes()

    class ElementData:
        def __init__(self, value, name="field", mesh=None):
            self.value = np.asarray(value)
            self.name = name
            self.mesh = mesh

    class MeshIO:
        meshes: dict[str, object] = {}

        @classmethod
        def read_msh(cls, path: str):
            return cls.meshes.get(path, Mesh())

        @classmethod
        def write_msh(cls, mesh, path: str) -> None:
            cls.meshes[path] = mesh
            _write(Path(path), "mesh")

    MeshIO.ElementData = ElementData

    class TDCSList:
        def __init__(self):
            self.mesh = None
            self.currents = []
            self.solver_options = "-ksp_type cg"
            self.cond = [SimpleNamespace(name="electrode", value=1.4)]
            self.electrode = []

        def add_electrode(self):
            electrode = SimpleNamespace()
            self.electrode.append(electrode)
            return electrode

        def _prepare(self):
            assert Path(self.eeg_cap).name == "cap.csv"
            return None

        def _place_electrodes(self):
            placements.append((self.electrode[0].centre, self.electrode[1].centre))
            return self.mesh, [1005, 1006]

        def cond2elmdata(self, mesh):
            return ElementData(
                np.asarray([0.275, 1.4, 0.126, 0.465, 0.0], dtype=np.float64),
                name="conductivity",
                mesh=mesh,
            )

    class SimStruct:
        TDCSLIST = TDCSList

    class Fem:
        @staticmethod
        def tdcs(mesh, cond, currents, electrode_surface_tags, **kwargs):
            return SimpleNamespace(mesh=mesh)

        @staticmethod
        def calc_fields(potential, fields, **kwargs):
            return potential.mesh

    stimulation = SimpleNamespace(
        pair1=SimpleNamespace(anode="F8", cathode="P7", current_a=0.001),
        pair2=SimpleNamespace(anode="F7", cathode="P8", current_a=0.0012),
        electrode_shape="ellipse",
        electrode_radius_mm=10.0,
        electrode_thickness_mm=2.0,
        electrode_conductivity=1.4,
    )

    def build_head(segmentation: Path, output: Path) -> Path:
        return _write(output, f"head:{segmentation.read_text()}")

    adapter = SimNIBS46RemeshAdapter(
        stimulation=stimulation,
        head_builder=build_head,
        fem_module=Fem,
        mesh_io_module=MeshIO,
        sim_struct_module=SimStruct,
        eeg_cap_path=_write(tmp_path / "cap.csv", "positions"),
        n_workers=8,
    )
    segmentation = _write(tmp_path / "corrected.nii.gz", "corrected")
    head = adapter.rebuild_head(segmentation, tmp_path / "head.msh")
    geometry = adapter.construct_electrode_geometry(
        head,
        pair=1,
        target="left_hippocampus",
        output=tmp_path / "pair1-geometry.msh",
        seed=None,
    )
    result = adapter.solve_component(geometry, tmp_path / "pair1-field.msh")

    assert placements == [("F8", "P7")]
    assert result.is_file()
    metadata = adapter.geometry_metadata(1)
    assert metadata["currents_a"] == [0.001, -0.001]
    assert metadata["electrode_surface_tags"] == [1005, 1006]
    assert metadata["conductivity_by_tag"] == {"2": 0.275, "100": 1.4}


def test_corrected_charm_builder_replaces_label_map_before_meshing(
    tmp_path: Path,
) -> None:
    import nibabel as nib

    affine = np.eye(4)
    t1 = tmp_path / "T1.nii.gz"
    t2 = tmp_path / "T2.nii.gz"
    corrected = tmp_path / "corrected.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.float32), affine), t1)
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.float32), affine), t2)
    corrected_values = np.full((2, 2, 2), 7, dtype=np.uint16)
    nib.save(nib.Nifti1Image(corrected_values, affine), corrected)
    workspace = tmp_path / "workspace"
    m2m = workspace / "m2m_sub-CC110174"
    observed_at_mesh: list[np.ndarray] = []

    def command_runner(command: list[str], cwd: Path) -> None:
        assert cwd == workspace
        if command[-1] == "--forceqform":
            label = m2m / "label_prep" / "tissue_labeling_upsampled.nii.gz"
            label.parent.mkdir(parents=True, exist_ok=True)
            nib.save(
                nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.uint16), affine),
                label,
            )
        else:
            label = m2m / "label_prep" / "tissue_labeling_upsampled.nii.gz"
            observed_at_mesh.append(np.asarray(nib.load(label).dataobj))
            _write(m2m / "sub-CC110174.msh", "head-mesh")

    builder = CorrectedCharmHeadBuilder(
        subject="sub-CC110174",
        t1_path=t1,
        t2_path=t2,
        workspace=workspace,
        command_runner=command_runner,
    )
    output = builder(corrected, tmp_path / "output" / "head.msh")

    assert output.read_text(encoding="utf-8") == "head-mesh"
    assert len(observed_at_mesh) == 1
    assert np.array_equal(observed_at_mesh[0], corrected_values)


def test_scaffold_is_prepared_once_and_fixed_label_builder_calls_only_meshmesh(
    tmp_path: Path,
) -> None:
    import nibabel as nib

    affine = np.eye(4)
    subject = "sub-CC110174"
    t1 = tmp_path / "T1.nii.gz"
    t2 = tmp_path / "T2.nii.gz"
    corrected = tmp_path / "corrected.nii.gz"
    for path in (t1, t2):
        nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.float32), affine), path)
    corrected_values = np.zeros((2, 2, 3), dtype=np.uint16)
    corrected_values[:, :, :2] = 7
    nib.save(nib.Nifti1Image(corrected_values, affine), corrected)
    scaffold_root = tmp_path / "scaffolds" / subject
    commands: list[list[str]] = []
    observed_at_temporary_mesh: list[np.ndarray] = []

    def scaffold_runner(command: list[str], cwd: Path) -> None:
        commands.append(command)
        assert cwd == scaffold_root / "attempts" / "attempt_001"
        if "--segment" in command:
            m2m = cwd / f"m2m_{subject}"
            label = m2m / "label_prep" / "tissue_labeling_upsampled.nii.gz"
            label.parent.mkdir(parents=True, exist_ok=True)
            nib.save(
                nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.uint16), affine), label
            )
        elif command == ["charm", subject, "--mesh"]:
            m2m = cwd / f"m2m_{subject}"
            label = m2m / "label_prep" / "tissue_labeling_upsampled.nii.gz"
            observed_at_temporary_mesh.append(np.asarray(nib.load(label).dataobj))
            _write(
                m2m / "eeg_positions" / "EEG10-10_UI_Jurak_2007.csv",
                "Electrode,0,0,0,F8\nElectrode,0,0,0,P8\n",
            )
            _write(m2m / f"{subject}.msh", "temporary-corrected-head-mesh")
        else:
            raise AssertionError(f"unexpected scaffold command: {command}")

    receipt = prepare_subject_scaffold(
        subject=subject,
        t1_path=t1,
        t2_path=t2,
        corrected_segmentation=corrected,
        scaffold_root=scaffold_root,
        expected_hashes={t1: _sha(t1), t2: _sha(t2), corrected: _sha(corrected)},
        command_runner=scaffold_runner,
        mesh_validator=lambda path: {
            "nodes": 100,
            "tetrahedra": 200,
            "tissue_tags": [1, 2, 3, 4, 5],
            "maximum_extent_mm": 200.0,
        },
        required_electrodes=("F8", "P8"),
    )

    assert commands == [
        [
            "charm",
            subject,
            str(t1),
            str(t2),
            "--registerT2",
            "--initatlas",
            "--segment",
            "--forceqform",
        ],
        ["charm", subject, "--mesh"],
    ]
    assert len(observed_at_temporary_mesh) == 1
    assert np.array_equal(observed_at_temporary_mesh[0], corrected_values)
    assert receipt["status"] == "ready"
    assert receipt["schema_version"] == 3
    assert receipt["attempt"] == 1
    assert receipt["generated_segmentation_authoritative"] is False
    assert (
        receipt["generated_segmentation_role"]
        == "bootstrap_only_replaced_before_meshing"
    )
    assert receipt["installed_corrected_label_sha256"] == _sha(corrected)
    assert receipt["eeg_cap_generation_label_sha256"] == _sha(corrected)
    assert (
        receipt["eeg_cap_geometry_policy"] == "generated_after_corrected_label_install"
    )
    assert receipt["required_electrodes"] == ["F8", "P8"]
    assert receipt["temporary_mesh_removed"] is True
    assert not (
        Path(receipt["attempt_root"]) / f"m2m_{subject}" / f"{subject}.msh"
    ).exists()
    assert receipt["corrected_label_mesh_qc"]["tetrahedra"] == 200
    scaffold_manifest = scaffold_root / "scaffold_manifest.json"
    assert (
        json.loads(scaffold_manifest.read_text(encoding="utf-8"))["status"] == "ready"
    )

    mesh_commands: list[list[str]] = []

    def mesh_runner(command: list[str], cwd: Path) -> None:
        mesh_commands.append(command)
        assert command[0] == "meshmesh"
        assert "charm" not in command
        assert command[-2:] == ["--nthreads", "8"]
        _write(Path(command[2]), "direct-fixed-label-mesh")

    builder = FixedLabelMeshBuilder(
        subject=subject,
        scaffold_manifest=scaffold_manifest,
        workspace=tmp_path / "mesh-workspace",
        nthreads=8,
        command_runner=mesh_runner,
    )
    output = builder(corrected, tmp_path / "task" / "head.msh")

    assert output.read_text(encoding="utf-8") == "direct-fixed-label-mesh"
    assert len(mesh_commands) == 1
    assert builder.eeg_cap_path.is_file()
    assert builder.provenance["segmentation_rerun"] is False
    assert builder.provenance["meshing_backend"] == "meshmesh"

    incomplete_cap = json.loads(scaffold_manifest.read_text(encoding="utf-8"))
    incomplete_cap["required_electrodes"] = ["Cz", "F8", "P8"]
    scaffold_manifest.write_text(json.dumps(incomplete_cap), encoding="utf-8")
    with pytest.raises(ValueError, match="required electrodes"):
        FixedLabelMeshBuilder(
            subject=subject,
            scaffold_manifest=scaffold_manifest,
            workspace=tmp_path / "incomplete-cap-workspace",
        )

    scaffold_manifest.write_text(json.dumps(receipt), encoding="utf-8")
    ambiguous = json.loads(scaffold_manifest.read_text(encoding="utf-8"))
    ambiguous.pop("segmentation_source_version")
    scaffold_manifest.write_text(json.dumps(ambiguous), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid SimNIBS 4.6 scaffold"):
        FixedLabelMeshBuilder(
            subject=subject,
            scaffold_manifest=scaffold_manifest,
            workspace=tmp_path / "ambiguous-workspace",
        )


def test_scaffold_retry_preserves_failed_attempt_and_promotes_only_success(
    tmp_path: Path,
) -> None:
    import nibabel as nib

    subject = "sub-CC110174"
    affine = np.eye(4)
    t1 = tmp_path / "T1.nii.gz"
    t2 = tmp_path / "T2.nii.gz"
    corrected = tmp_path / "corrected.nii.gz"
    for path in (t1, t2, corrected):
        nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.uint16), affine), path)
    scaffold_root = tmp_path / "scaffolds" / subject
    charm_calls = 0

    def runner(command: list[str], cwd: Path) -> None:
        nonlocal charm_calls
        if "--segment" in command:
            charm_calls += 1
            if charm_calls == 1:
                _write(cwd / "partial-charm-output", "partial")
                raise RuntimeError("injected scaffold failure")
            m2m = cwd / f"m2m_{subject}"
            label = m2m / "label_prep" / "tissue_labeling_upsampled.nii.gz"
            label.parent.mkdir(parents=True, exist_ok=True)
            nib.save(
                nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.uint16), affine), label
            )
        elif command == ["charm", subject, "--mesh"]:
            m2m = cwd / f"m2m_{subject}"
            _write(
                m2m / "eeg_positions" / "EEG10-10_UI_Jurak_2007.csv",
                "Electrode,0,0,0,F8\n",
            )
            _write(m2m / f"{subject}.msh", "validation-mesh")
        else:
            raise AssertionError(f"unexpected scaffold command: {command}")

    kwargs = {
        "subject": subject,
        "t1_path": t1,
        "t2_path": t2,
        "corrected_segmentation": corrected,
        "scaffold_root": scaffold_root,
        "expected_hashes": {
            t1: _sha(t1),
            t2: _sha(t2),
            corrected: _sha(corrected),
        },
        "command_runner": runner,
        "mesh_validator": lambda path: {
            "nodes": 100,
            "tetrahedra": 200,
            "tissue_tags": [1, 2, 3],
            "maximum_extent_mm": 200.0,
        },
        "required_electrodes": ("F8",),
    }
    with pytest.raises(RuntimeError, match="injected scaffold failure"):
        prepare_subject_scaffold(**kwargs)
    assert (scaffold_root / "attempts/attempt_001/partial-charm-output").is_file()
    assert not (scaffold_root / "scaffold_manifest.json").exists()

    receipt = prepare_subject_scaffold(**kwargs)
    assert receipt["attempt"] == 2
    assert Path(receipt["attempt_root"]) == (scaffold_root / "attempts" / "attempt_002")
    assert Path(receipt["installed_corrected_label"]).is_relative_to(
        scaffold_root / "attempts" / "attempt_002"
    )
    schema2 = dict(receipt)
    schema2["schema_version"] = 2
    (scaffold_root / "scaffold_manifest.json").write_text(
        json.dumps(schema2), encoding="utf-8"
    )

    rebuilt = prepare_subject_scaffold(**kwargs)

    assert rebuilt["attempt"] == 3
    assert (scaffold_root / "attempts/attempt_002").is_dir()
    assert Path(rebuilt["installed_corrected_label"]).is_relative_to(
        scaffold_root / "attempts/attempt_003"
    )


def test_scaffold_worker_requires_every_configured_montage_electrode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subject = "sub-CC110174"
    inputs = SimpleNamespace(
        t1=tmp_path / "T1.nii.gz",
        t2=tmp_path / "T2.nii.gz",
        corrected_segmentation=tmp_path / "corrected.nii.gz",
    )
    profile = SimpleNamespace(
        subject_inputs={subject: inputs},
        source_image_sha256={subject: {"t1": "t1-hash", "t2": "t2-hash"}},
        study_config=SimpleNamespace(
            targets=("left_hippocampus", "right_m1"),
            corrected_segmentation_sha256={subject: "seg-hash"},
        ),
        montage_presets={
            "left_hippocampus": "left-preset",
            "right_m1": "right-preset",
        },
        targets_csv=tmp_path / "targets.csv",
        cache_root=tmp_path / "cache",
    )
    stimulations = {
        "left-preset": SimpleNamespace(
            pair1=SimpleNamespace(anode="F8", cathode="P8"),
            pair2=SimpleNamespace(anode="T7", cathode="P7"),
        ),
        "right-preset": SimpleNamespace(
            pair1=SimpleNamespace(anode="Fp2", cathode="F6"),
            pair2=SimpleNamespace(anode="C4", cathode="CP2"),
        ),
    }
    observed: dict[str, object] = {}

    monkeypatch.setattr(
        worker,
        "resolve_confirmed_stimulation",
        lambda preset, *, targets_csv: stimulations[preset],
    )

    def fake_prepare_subject_scaffold(**kwargs):
        observed.update(kwargs)
        return {"status": "ready"}

    monkeypatch.setattr(
        worker, "prepare_subject_scaffold", fake_prepare_subject_scaffold
    )

    result = worker._prepare_scaffold(profile, {"subject_index": 0})

    assert result == {"status": "ready"}
    assert observed["required_electrodes"] == (
        "C4",
        "CP2",
        "F6",
        "F8",
        "Fp2",
        "P7",
        "P8",
        "T7",
    )


def test_remesh_adapter_accepts_explicit_runtime_and_conductivity_overrides(
    tmp_path: Path,
) -> None:
    class Mesh:
        class Elm:
            tag1 = np.asarray([2], dtype=np.int64)
            elm_type = np.asarray([4], dtype=np.int64)

        elm = Elm()

    class ElementData:
        def __init__(self, value):
            self.value = np.asarray(value, dtype=np.float64)

    class MeshIO:
        @staticmethod
        def read_msh(path: str):
            return Mesh()

        @staticmethod
        def write_msh(mesh, path: str) -> None:
            _write(Path(path), "mesh")

    class TDCSList:
        def __init__(self):
            self.mesh = None
            self.currents = []
            self.solver_options = None
            self.cond = [
                SimpleNamespace(name="Bone", value=0.0),
                SimpleNamespace(name="Eye_balls", value=0.0),
                SimpleNamespace(name="Saline", value=0.0),
            ]
            self.electrode = []

        def add_electrode(self):
            electrode = SimpleNamespace()
            self.electrode.append(electrode)
            return electrode

        def _prepare(self):
            return None

        def _place_electrodes(self):
            assert self.cond[0].value == pytest.approx(0.01)
            assert self.cond[1].value == pytest.approx(0.5)
            assert self.cond[2].value == pytest.approx(1.4)
            return self.mesh, [2101, 2102]

        def cond2elmdata(self, mesh):
            return ElementData([0.276])

    stimulation = SimpleNamespace(
        pair1=SimpleNamespace(anode="F8", cathode="P8", current_a=0.002),
        pair2=SimpleNamespace(anode="T7", cathode="P7", current_a=0.0015),
        electrode_conductivity=1.4,
        electrode_shape="ellipse",
        electrode_radius_mm=10.0,
        electrode_thickness_mm=2.0,
    )
    cap = _write(tmp_path / "cap.csv", "cap")
    adapter = SimNIBS46RemeshAdapter(
        stimulation=stimulation,
        head_builder=lambda *_: (_ for _ in ()).throw(AssertionError("not called")),
        fem_module=SimpleNamespace(),
        mesh_io_module=MeshIO,
        sim_struct_module=SimpleNamespace(TDCSLIST=TDCSList),
        eeg_cap_path=cap,
        simnibs_version="4.0.1",
        conductivity_overrides_by_name={
            "Skull": 0.01,
            "Eye": 0.5,
            "Saline": 1.4,
        },
        conductivity_aliases={
            "Skull": ("Skull", "Bone"),
            "Eye": ("Eye", "Eye_balls"),
            "Saline": ("Saline",),
        },
        require_all_conductivity_overrides=True,
    )
    assert adapter.version == "4.0.1"
    head = _write(tmp_path / "head.msh", "head")
    adapter.construct_electrode_geometry(
        head,
        pair=1,
        target="left_hippocampus",
        output=tmp_path / "pair1.msh",
        seed=None,
    )
    metadata = adapter.geometry_metadata(1)
    assert metadata["conductivity_overrides_by_name"] == {
        "Skull": 0.01,
        "Eye": 0.5,
        "Saline": 1.4,
    }
    assert metadata["conductivity_runtime_names_by_configured_name"] == {
        "Skull": ["Bone"],
        "Eye": ["Eye_balls"],
        "Saline": ["Saline"],
    }
    assert metadata["missing_conductivity_overrides"] == []
