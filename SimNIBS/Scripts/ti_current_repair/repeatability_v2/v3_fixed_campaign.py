"""Source inventory, cache preparation, stages and validation for v3 fixed FEM."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from typing import Callable, Iterable, Mapping

import numpy as np

from .cache import prepare_pair_caches, select_representative_repeat
from .config import CANONICAL_SUBJECTS, TARGETS
from .orchestration import StageSpec
from .production_controller import WaveJob, WaveSpec
from .v3_fixed_profile import V3FixedProfile


SIMNIBS_VERSION = "3.2.6"
SIMNIBS_MODULE = "SimNIBS/3.2.6-foss-2023a"
SOURCE_BACKEND = "simnibs-3.2.6-harmonized-corrected-label-v2"
RUNTIME_KEY = "simnibs_326_harmonized_runtime"
SEGMENTATION_POLICY = "harmonized_corrected_labels"
SEGMENTATION_SOURCE_VERSION = "4.0.1_corrected"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_RUNTIME = {
    "simnibs_version": SIMNIBS_VERSION,
    "simnibs_module": SIMNIBS_MODULE,
    "backend": SOURCE_BACKEND,
}


def _runtime_matches_expected(runtime: object) -> bool:
    return isinstance(runtime, Mapping) and all(
        runtime.get(key) == value for key, value in EXPECTED_RUNTIME.items()
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_file(path: Path, label: str, *, root: Path | None = None) -> Path:
    if path.is_symlink():
        raise ValueError(f"{label} cannot be a symbolic link: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    resolved = path.resolve(strict=True)
    if root is not None and not resolved.is_relative_to(root.resolve(strict=True)):
        raise ValueError(f"{label} escapes the read-only dataset root: {path}")
    return resolved


def _read_v3_source_manifest(
    manifest_path: Path,
    *,
    subject: str,
    repeat: int,
) -> tuple[dict[str, object], dict[str, object]]:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Unreadable source task manifest: {manifest_path}") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"Source task manifest is not a JSON object: {manifest_path}")
    expected_identity = {
        "subject": subject,
        "condition": "remesh",
        "repeat_index": repeat,
        "repeat_tag": f"repeat_{repeat:03d}",
    }
    if any(manifest.get(key) != value for key, value in expected_identity.items()):
        raise ValueError(f"Source task manifest identity differs: {manifest_path}")
    runtime = manifest.get(RUNTIME_KEY)
    if not _runtime_matches_expected(runtime):
        raise ValueError(f"Source lacks the exact harmonized runtime: {manifest_path}")
    stimulation = manifest.get("stimulation")
    if not isinstance(stimulation, Mapping) or any(
        not isinstance(stimulation.get(f"pair{pair}"), Mapping) for pair in (1, 2)
    ):
        raise ValueError(f"Source stimulation provenance is incomplete: {manifest_path}")
    electrode = stimulation.get("electrode")
    if not isinstance(electrode, Mapping):
        raise ValueError(f"Source stimulation provenance is incomplete: {manifest_path}")
    for pair in (1, 2):
        pair_config = stimulation[f"pair{pair}"]
        current = float(pair_config.get("current_a", np.nan))
        if (
            not str(pair_config.get("anode", "")).strip()
            or not str(pair_config.get("cathode", "")).strip()
            or not np.isfinite(current)
            or current <= 0.0
        ):
            raise ValueError(
                f"Source stimulation provenance is incomplete: {manifest_path}"
            )
    electrode_numbers = (
        float(electrode.get("radius_mm", np.nan)),
        float(electrode.get("thickness_mm", np.nan)),
        float(electrode.get("conductivity", np.nan)),
    )
    if (
        not str(electrode.get("shape", "")).strip()
        or not all(np.isfinite(value) and value > 0.0 for value in electrode_numbers)
    ):
        raise ValueError(f"Source stimulation provenance is incomplete: {manifest_path}")
    return dict(runtime), dict(stimulation)


def select_v3_cache_sources(
    rows: Iterable[Mapping[str, object]],
) -> tuple[dict[str, object], ...]:
    """Validate the 800 selection-only rows and choose one source per cell."""

    materialized = [dict(row) for row in rows]
    if len(materialized) != 800:
        raise ValueError(f"Expected exactly 800 v3 remesh selection rows; observed {len(materialized)}")
    identities: set[tuple[str, str, int]] = set()
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    subjects: set[str] = set()
    for row in materialized:
        subject = str(row.get("subject", ""))
        target = str(row.get("target", ""))
        repeat = int(row.get("repeat", -1))
        identity = subject, target, repeat
        if identity in identities:
            raise ValueError(f"Duplicate v3 selection row: {identity}")
        identities.add(identity)
        subjects.add(subject)
        if str(row.get("version", "")) != "simnibs326" or str(
            row.get("simnibs_version", "")
        ) != SIMNIBS_VERSION:
            raise ValueError("Selection rows must identify SimNIBS 3.2.6")
        if target not in TARGETS or str(row.get("condition", "")) != "remesh":
            raise ValueError("Selection rows must cover both canonical remesh targets")
        if not 1 <= repeat <= 40 or row.get("repeat_tag") != f"repeat_{repeat:03d}":
            raise ValueError("Selection row repeat identity is invalid")
        if row.get("preliminary") is not True:
            raise ValueError("Only the validated preliminary table is allowed as a selection-only index")
        if row.get("outcome_mode") != "ti_target":
            raise ValueError("Selection rows must contain the native TI target outcome")
        if (
            row.get("stored_field_dtype") != "float64"
            or row.get("analysis_dtype") != "float64"
        ):
            raise ValueError("Selection rows must preserve native float64 fields")
        if SHA256.fullmatch(str(row.get("source_msh_sha256", ""))) is None:
            raise ValueError("Selection source hash is not a SHA-256 digest")
        value = float(row.get("roi_median_v_per_m", np.nan))
        if not np.isfinite(value):
            raise ValueError("Selection ROI medians must be finite")
        grouped[(subject, target)].append(row)
    if subjects != set(CANONICAL_SUBJECTS):
        raise ValueError("Selection rows do not contain the canonical cohort")
    expected_cells = {
        (subject, target) for subject in CANONICAL_SUBJECTS for target in TARGETS
    }
    if set(grouped) != expected_cells or any(len(grouped[cell]) != 40 for cell in grouped):
        raise ValueError("Selection rows do not cover 20 cells x 40 repeats")
    selected: list[dict[str, object]] = []
    for target in TARGETS:
        for subject in CANONICAL_SUBJECTS:
            row = select_representative_repeat(grouped[(subject, target)])
            selected.append(
                {
                    **row,
                    "selection_only": True,
                    "final_results_eligible": False,
                }
            )
    return tuple(selected)


def validate_v3_source_selection(
    selection: Mapping[str, object], *, dataset_root: Path
) -> dict[str, object]:
    """Bind one selected metric row to its immutable source manifest and meshes."""

    root = dataset_root.expanduser()
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Dataset root is missing or unsafe: {root}")
    subject = str(selection.get("subject", ""))
    target = str(selection.get("target", ""))
    repeat = int(selection.get("repeat", -1))
    if subject not in CANONICAL_SUBJECTS or target not in TARGETS or not 1 <= repeat <= 40:
        raise ValueError("Selected source identity is outside the canonical scope")
    if (
        selection.get("selection_only") is not True
        or selection.get("final_results_eligible") is not False
    ):
        raise ValueError("Selected source is not marked for selection-only use")
    ti_candidate = Path(str(selection.get("source_msh_path", "")))
    ti = _safe_file(ti_candidate, "selected TI mesh", root=root)
    expected_ti_hash = str(selection.get("source_msh_sha256", ""))
    observed_ti_hash = _sha256(ti)
    if expected_ti_hash != observed_ti_hash:
        raise ValueError(
            f"Selected TI mesh hash differs: {observed_ti_hash} != {expected_ti_hash}"
        )
    output_root = ti.parent
    pair_paths: dict[str, str] = {}
    for pair in (1, 2):
        path = _safe_file(
            output_root / f"{subject}_TDCS_{pair}_scalar.msh",
            f"pair-{pair} component mesh",
            root=root,
        )
        pair_paths[str(pair)] = str(path)
    manifest_path = _safe_file(
        ti.parents[4] / "task_manifest.json", "source task manifest", root=root
    )
    runtime, stimulation = _read_v3_source_manifest(
        manifest_path, subject=subject, repeat=repeat
    )
    return {
        **dict(selection),
        "status": "ready",
        "runtime": runtime,
        "source_backend": SOURCE_BACKEND,
        "component_geometry_paths": pair_paths,
        "source_task_manifest": str(manifest_path),
        "source_task_manifest_sha256": _sha256(manifest_path),
        "stimulation": stimulation,
    }


def build_v3_source_inventory(
    metric_rows: Iterable[Mapping[str, object]],
    geometry_rows: Iterable[Mapping[str, object]],
    *,
    dataset_root: Path,
) -> dict[str, object]:
    """Validate every native v3 remesh source before choosing cache inputs."""

    root = dataset_root.expanduser()
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Dataset root is missing or unsafe: {root}")
    root = root.resolve(strict=True)
    metrics = [dict(row) for row in metric_rows]
    geometry = [dict(row) for row in geometry_rows]
    selected = select_v3_cache_sources(metrics)
    ti_by_identity: dict[tuple[str, str, int], Path] = {}
    manifest_by_identity: dict[tuple[str, str, int], Path] = {}
    for row in metrics:
        subject = str(row["subject"])
        target = str(row["target"])
        repeat = int(row["repeat"])
        identity = subject, target, repeat
        ti = _safe_file(
            Path(str(row["source_msh_path"])),
            f"TI mesh for {identity}",
            root=root,
        )
        if ti.name != "TI.msh" or _sha256(ti) != str(row["source_msh_sha256"]):
            raise ValueError(f"TI mesh hash or path differs for {identity}")
        manifest = _safe_file(
            ti.parents[4] / "task_manifest.json",
            f"task manifest for {identity}",
            root=root,
        )
        _read_v3_source_manifest(manifest, subject=subject, repeat=repeat)
        ti_by_identity[identity] = ti
        manifest_by_identity[identity] = manifest

    if len(geometry) != 1600:
        raise ValueError(
            f"Expected exactly 1,600 v3 component-geometry rows; observed {len(geometry)}"
        )
    geometry_identities: set[tuple[str, str, int, int]] = set()
    for row in geometry:
        subject = str(row.get("subject", ""))
        target = str(row.get("target", ""))
        repeat = int(row.get("repeat", -1))
        pair = int(row.get("pair", -1))
        identity = subject, target, repeat
        geometry_identity = subject, target, repeat, pair
        if geometry_identity in geometry_identities:
            raise ValueError(f"Duplicate v3 component-geometry row: {geometry_identity}")
        geometry_identities.add(geometry_identity)
        if (
            identity not in ti_by_identity
            or pair not in (1, 2)
            or row.get("version") != "simnibs326"
            or row.get("simnibs_version") != SIMNIBS_VERSION
            or row.get("condition") != "remesh"
            or row.get("repeat_tag") != f"repeat_{repeat:03d}"
            or row.get("preliminary") is not True
            or SHA256.fullmatch(str(row.get("geometry_sha256", ""))) is None
            or SHA256.fullmatch(str(row.get("source_msh_sha256", ""))) is None
        ):
            raise ValueError(f"Invalid v3 component-geometry provenance: {geometry_identity}")
        expected_component = ti_by_identity[identity].with_name(
            f"{subject}_TDCS_{pair}_scalar.msh"
        )
        component = _safe_file(
            Path(str(row.get("source_msh_path", ""))),
            f"pair-{pair} component mesh for {identity}",
            root=root,
        )
        if component != expected_component or _sha256(component) != str(
            row["source_msh_sha256"]
        ):
            raise ValueError(f"Component mesh hash or path differs for {geometry_identity}")
        recorded_manifest = _safe_file(
            Path(str(row.get("task_manifest", ""))),
            f"recorded task manifest for {geometry_identity}",
            root=root,
        )
        expected_manifest = manifest_by_identity[identity]
        if (
            recorded_manifest != expected_manifest
            or _sha256(recorded_manifest)
            != str(row.get("task_manifest_sha256", ""))
        ):
            raise ValueError(
                f"Task-manifest binding differs for {geometry_identity}"
            )
    expected_geometry = {
        (subject, target, repeat, pair)
        for subject in CANONICAL_SUBJECTS
        for target in TARGETS
        for repeat in range(1, 41)
        for pair in (1, 2)
    }
    if geometry_identities != expected_geometry:
        raise ValueError("Component-geometry rows do not cover the exact v3 remesh scope")
    ready_selections = tuple(
        validate_v3_source_selection(row, dataset_root=root) for row in selected
    )
    return {
        "status": "ready",
        "dataset_root": str(root),
        "ti_meshes": len(metrics),
        "component_meshes": len(geometry),
        "source_manifests": len(manifest_by_identity),
        "selections": ready_selections,
        "selection_only": True,
        "final_results_eligible": False,
    }


def prepare_v3_fixed_caches(
    selections: Iterable[Mapping[str, object]],
    *,
    cache_root: Path,
    adapter: object,
    allow_invalid_cache_recovery: bool = False,
) -> tuple[dict[str, object], ...]:
    """Create field-free pair caches from already validated source selections."""

    caches: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for raw in selections:
        selection = dict(raw)
        if selection.get("status") != "ready" or not _runtime_matches_expected(
            selection.get("runtime")
        ):
            raise ValueError("V3 cache source has not passed source validation")
        subject = str(selection["subject"])
        target = str(selection["target"])
        cell = subject, target
        if cell in seen:
            raise ValueError(f"Duplicate v3 cache source: {cell}")
        seen.add(cell)
        pair_metadata: dict[str, dict[str, object]] = {}
        for pair in (1, 2):
            key = str(pair)
            metadata = adapter.solver_metadata(
                Path(str(selection["component_geometry_paths"][key])),
                pair=pair,
                stimulation=selection["stimulation"],
            )
            if int(metadata.get("pair", -1)) != pair:
                raise ValueError(f"Solver metadata has the wrong pair identity: {pair}")
            pair_metadata[key] = dict(metadata)
        shared_keys = ("conductivity_by_tag", "solver_options", "n_workers")
        if any(
            pair_metadata["1"].get(key) != pair_metadata["2"].get(key)
            for key in shared_keys
        ):
            raise ValueError("Pair solver metadata differs for a shared FEM setting")
        remesh_manifest = {
            "subject": subject,
            "target": target,
            "repeat": int(selection["repeat"]),
            "segmentation_policy": SEGMENTATION_POLICY,
            "segmentation_source_version": SEGMENTATION_SOURCE_VERSION,
            "source_backend": SOURCE_BACKEND,
            "component_geometry_paths": dict(selection["component_geometry_paths"]),
            "currents_a": {
                pair: pair_metadata[pair]["currents_a"] for pair in ("1", "2")
            },
            "conductivity_by_tag": pair_metadata["1"]["conductivity_by_tag"],
            "electrode_surface_tags": {
                pair: pair_metadata[pair]["electrode_surface_tags"]
                for pair in ("1", "2")
            },
            "electrode_names": {
                pair: pair_metadata[pair].get("electrode_names", [])
                for pair in ("1", "2")
            },
            "solver_options": pair_metadata["1"].get("solver_options"),
            "n_workers": int(pair_metadata["1"].get("n_workers", 8)),
        }
        caches.append(
            prepare_pair_caches(
                remesh_manifest=remesh_manifest,
                cache_root=cache_root,
                adapter=adapter,
                segmentation_policy=SEGMENTATION_POLICY,
                segmentation_source_version=SEGMENTATION_SOURCE_VERSION,
                source_backend=SOURCE_BACKEND,
                allow_invalid_cache_recovery=allow_invalid_cache_recovery,
            )
        )
    return tuple(caches)


def extract_v3_fixed_task(
    profile: V3FixedProfile,
    task_index: int,
    *,
    extractor: Callable[..., dict[str, object]] | None = None,
) -> dict[str, object]:
    """Run authoritative native extraction for one validated v3 fixed task."""

    from .native_pipeline import extract_task_manifest
    from .v3_audit import v3_fixed_task_identity

    task = v3_fixed_task_identity(task_index)
    atlas = profile.atlas_paths[task.subject]
    if atlas.is_symlink() or not atlas.is_file():
        raise FileNotFoundError(f"Missing or unsafe v3 extraction atlas: {atlas}")
    observed_atlas_hash = _sha256(atlas)
    expected_atlas_hash = profile.atlas_sha256[task.subject]
    if observed_atlas_hash != expected_atlas_hash:
        raise ValueError(
            f"V3 extraction atlas hash differs: {observed_atlas_hash} != "
            f"{expected_atlas_hash}"
        )
    task_root = (
        profile.output_root
        / task.subject
        / task.target
        / task.condition
        / task.repeat_tag
    )
    manifest_path = _safe_file(
        task_root / "task_manifest.json",
        "v3 fixed simulation manifest",
        root=profile.output_root,
    )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Unreadable v3 fixed manifest: {manifest_path}") from error
    expected_identity = {
        "status": "complete",
        "simnibs_version": SIMNIBS_VERSION,
        "subject": task.subject,
        "target": task.target,
        "condition": task.condition,
        "repeat": task.repeat,
        "repeat_tag": task.repeat_tag,
        "electrode_placement_invoked": False,
    }
    if not isinstance(manifest, dict) or any(
        manifest.get(key) != value for key, value in expected_identity.items()
    ):
        raise ValueError(f"V3 fixed manifest identity differs: {manifest_path}")
    implementation = extractor or extract_task_manifest
    return implementation(
        manifest_path=manifest_path,
        atlas_path=atlas,
        output_root=task_root / "_native_metrics",
    )


def _stage(
    name: str,
    task_count: int,
    dependencies: tuple[str, ...] = (),
    *,
    simulation: bool = False,
) -> StageSpec:
    return StageSpec(
        name=name,
        task_count=task_count,
        dependencies=dependencies,
        cpus=8 if simulation else 1,
        memory_gb=32 if simulation else 8,
        walltime="08:00:00" if simulation else "02:00:00",
        concurrency=min(task_count, 50),
    )


def build_v3_fixed_stage_plan() -> tuple[StageSpec, ...]:
    return (
        _stage("cache_preparation", 20),
        _stage("fixed_simulation", 800, ("cache_preparation",), simulation=True),
        _stage("native_extraction", 800, ("fixed_simulation",)),
        _stage("final_validation", 1, ("native_extraction",)),
    )


def _wave_job(
    receipt_key: str,
    stage: StageSpec,
    *,
    depends_on: tuple[str, ...] = (),
) -> WaveJob:
    return WaveJob(
        receipt_key=receipt_key,
        worker_stage=stage.name,
        array_start=0,
        array_end=stage.task_count - 1,
        concurrency=stage.concurrency,
        cpus=stage.cpus,
        memory_gb=stage.memory_gb,
        walltime=stage.walltime,
        depends_on=depends_on,
    )


def build_v3_fixed_wave_plan() -> tuple[WaveSpec, ...]:
    stages = {stage.name: stage for stage in build_v3_fixed_stage_plan()}
    return (
        WaveSpec(
            key="cache_preparation",
            validation_keys=(),
            jobs=(_wave_job("cache_preparation", stages["cache_preparation"]),),
        ),
        WaveSpec(
            key="fixed_simulation",
            validation_keys=("cache_preparation",),
            jobs=(_wave_job("fixed_simulation", stages["fixed_simulation"]),),
        ),
        WaveSpec(
            key="extraction_and_validation",
            validation_keys=("fixed_simulation",),
            jobs=(
                _wave_job("native_extraction", stages["native_extraction"]),
                _wave_job(
                    "final_validation",
                    stages["final_validation"],
                    depends_on=("native_extraction",),
                ),
            ),
            attach_controller=False,
        ),
    )


def validate_v3_fixed_records(
    cache_records: Iterable[Mapping[str, object]],
    task_records: Iterable[Mapping[str, object]],
    geometry_rows: Iterable[Mapping[str, object]],
) -> dict[str, object]:
    """Validate the exact production record scope before writing a receipt."""

    caches = [dict(record) for record in cache_records]
    tasks = [dict(record) for record in task_records]
    geometry = [dict(record) for record in geometry_rows]
    if len(caches) != 20 or len(tasks) != 800 or len(geometry) != 1600:
        raise ValueError("V3 fixed validation scope must be 20 caches, 800 tasks and 1,600 geometry rows")
    cache_by_cell: dict[tuple[str, str], dict[str, object]] = {}
    for cache in caches:
        cell = str(cache.get("subject", "")), str(cache.get("target", ""))
        hashes = cache.get("geometry_sha256")
        pair_caches = cache.get("pair_caches")
        if (
            cache.get("status") != "ready"
            or cache.get("segmentation_policy") != SEGMENTATION_POLICY
            or cache.get("segmentation_source_version")
            != SEGMENTATION_SOURCE_VERSION
            or cache.get("source_backend") != SOURCE_BACKEND
            or cache.get("result_fields_removed") is not True
            or cache.get("pair_specific") is not True
            or cell in cache_by_cell
            or cell[0] not in CANONICAL_SUBJECTS
            or cell[1] not in TARGETS
            or not isinstance(hashes, Mapping)
            or set(map(str, hashes)) != {"1", "2"}
            or any(
                SHA256.fullmatch(str(hashes.get(pair, ""))) is None
                for pair in ("1", "2")
            )
            or not isinstance(pair_caches, Mapping)
            or set(map(str, pair_caches)) != {"1", "2"}
        ):
            raise ValueError("V3 fixed cache records are incomplete")
        cache_by_cell[cell] = cache
    expected_cells = {
        (subject, target) for subject in CANONICAL_SUBJECTS for target in TARGETS
    }
    if set(cache_by_cell) != expected_cells:
        raise ValueError("V3 fixed cache records do not cover all 20 cells")
    task_identities: set[tuple[str, str, int]] = set()
    for task in tasks:
        subject = str(task.get("subject", ""))
        target = str(task.get("target", ""))
        repeat = int(task.get("repeat", -1))
        identity = subject, target, repeat
        if identity in task_identities:
            raise ValueError(f"Duplicate V3 fixed task record: {identity}")
        task_identities.add(identity)
        cache = cache_by_cell.get((subject, target))
        if (
            task.get("status") != "complete"
            or task.get("simnibs_version") != SIMNIBS_VERSION
            or task.get("condition") != "fixed_mesh"
            or not 1 <= repeat <= 40
            or cache is None
            or dict(task.get("geometry_sha256", {}))
            != dict(cache["geometry_sha256"])
        ):
            raise ValueError("V3 fixed task identity or invariant geometry differs")
        if task.get("electrode_placement_invoked") is not False:
            raise ValueError("V3 fixed task records an electrode placement event")
        events = task.get("events")
        component_events = (
            [
                event
                for event in events
                if isinstance(event, Mapping)
                and event.get("operation") == "existing_mesh_component_solved"
            ]
            if isinstance(events, list)
            else []
        )
        if [event.get("pair") for event in component_events] != [1, 2] or any(
            isinstance(event, Mapping)
            and "placement" in str(event.get("operation", "")).casefold()
            for event in (events if isinstance(events, list) else [])
        ):
            raise ValueError("V3 fixed task solver-only event contract differs")
        components = task.get("component_field_paths")
        if (
            not isinstance(components, Mapping)
            or set(map(str, components)) != {"1", "2"}
            or any(not str(components[pair]) for pair in ("1", "2"))
        ):
            raise ValueError("V3 fixed task lacks two component fields")
        if not str(task.get("ti_msh_path", "")):
            raise ValueError("V3 fixed task lacks a TI field")
    expected_tasks = {
        (subject, target, repeat)
        for subject in CANONICAL_SUBJECTS
        for target in TARGETS
        for repeat in range(1, 41)
    }
    if task_identities != expected_tasks:
        raise ValueError("V3 fixed task records do not cover the exact 800-task scope")
    geometry_identities: set[tuple[str, str, int, int]] = set()
    for row in geometry:
        subject = str(row.get("subject", ""))
        target = str(row.get("target", ""))
        repeat = int(row.get("repeat", -1))
        pair = int(row.get("pair", -1))
        identity = subject, target, repeat, pair
        if identity in geometry_identities:
            raise ValueError(f"Duplicate V3 geometry row: {identity}")
        geometry_identities.add(identity)
        cache = cache_by_cell.get((subject, target))
        if (
            row.get("condition") != "fixed_mesh"
            or cache is None
            or pair not in (1, 2)
            or not 1 <= repeat <= 40
            or str(row.get("geometry_sha256", ""))
            != str(cache["geometry_sha256"][str(pair)])
        ):
            raise ValueError("V3 geometry rows do not preserve invariant pair geometry")
    expected_geometry = {
        (subject, target, repeat, pair)
        for subject in CANONICAL_SUBJECTS
        for target in TARGETS
        for repeat in range(1, 41)
        for pair in (1, 2)
    }
    if geometry_identities != expected_geometry:
        raise ValueError("V3 geometry rows do not cover the exact 1,600-row scope")
    return {
        "status": "complete",
        "fixed_caches": len(caches),
        "tasks": len(tasks),
        "component_fields": len(tasks) * 2,
        "ti_fields": len(tasks),
        "geometry_rows": len(geometry),
        "electrode_placement_events": 0,
    }
