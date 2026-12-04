"""Build and probe the canonical SimNIBS 4.6 production campaign."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Iterable

import numpy as np

from .config import (
    CANONICAL_SUBJECTS,
    CONDITIONS,
    EXPECTED_ELECTRODE_POLICY,
    EXPECTED_HEAD_POLICY,
    TARGETS,
)
from .inventory import sha256_file
from .profile import load_profile, verify_profile_source_inputs


EXPECTED_MODULE = "SimNIBS/4.6.0-foss-2025b"
STAGED_KINDS = ("t1", "t2", "segmentation")


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _required_new_root(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve(strict=False)
    if resolved.exists() or resolved.is_symlink():
        raise ValueError(f"{label} must be a new path: {resolved}")
    return resolved


def current_code_commit() -> str:
    scripts_root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=scripts_root, text=True
    ).strip()
    if re.fullmatch(r"[0-9a-f]{40,64}", commit) is None:
        raise RuntimeError(f"Invalid Git commit identity: {commit}")
    return commit


def _read_staged_manifest(root: Path) -> dict[tuple[str, str], Path]:
    manifest = root / "dataset_manifest.tsv"
    metadata_path = root / "dataset_metadata.json"
    if not manifest.is_file() or manifest.is_symlink():
        raise FileNotFoundError(f"Missing staged dataset manifest: {manifest}")
    if not metadata_path.is_file() or metadata_path.is_symlink():
        raise FileNotFoundError(f"Missing staged dataset metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("Staged dataset metadata must be a JSON object")
    expected_metadata = {
        "schema_version": 1,
        "source_layout": "final132-scaffold",
        "subject_count": len(CANONICAL_SUBJECTS),
        "required_file_count": len(CANONICAL_SUBJECTS) * len(STAGED_KINDS),
        "source_hashes_verified": True,
        "subjects": list(CANONICAL_SUBJECTS),
    }
    mismatched = [
        key
        for key, expected in expected_metadata.items()
        if metadata.get(key) != expected
    ]
    if mismatched:
        raise ValueError(f"Staged dataset metadata mismatch: {mismatched}")

    with manifest.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != len(CANONICAL_SUBJECTS) * len(STAGED_KINDS):
        raise ValueError(
            f"Staged dataset manifest contains {len(rows)} rows; expected 30"
        )
    expected_keys = {
        (subject, kind) for subject in CANONICAL_SUBJECTS for kind in STAGED_KINDS
    }
    observed: dict[tuple[str, str], Path] = {}
    root_resolved = root.resolve(strict=True)
    for row in rows:
        key = (str(row.get("subject", "")), str(row.get("kind", "")))
        if key not in expected_keys:
            raise ValueError(f"Unexpected staged input identity: {key}")
        if key in observed:
            raise ValueError(f"Duplicate staged input identity: {key}")
        relative = Path(str(row.get("destination", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe staged destination: {relative}")
        candidate = root / relative
        if candidate.is_symlink():
            raise ValueError(f"Unsafe staged input: {candidate}")
        path = candidate.resolve(strict=True)
        if not path.is_relative_to(root_resolved) or not path.is_file():
            raise ValueError(f"Unsafe staged input: {path}")
        expected_hash = str(row.get("sha256", ""))
        observed_hash = sha256_file(path)
        if observed_hash != expected_hash:
            raise ValueError(
                f"hash mismatch for staged input {path}: {observed_hash} != {expected_hash}"
            )
        expected_size = int(row.get("size_bytes", -1))
        if expected_size <= 0 or path.stat().st_size != expected_size:
            raise ValueError(f"size mismatch for staged input: {path}")
        selected = path
        if key[1] == "segmentation" and row.get("transform") == "gunzip":
            source_candidate = Path(str(row.get("source", ""))).expanduser()
            if not source_candidate.is_absolute() or source_candidate.is_symlink():
                raise ValueError(
                    f"Unsafe corrected segmentation source: {source_candidate}"
                )
            source = source_candidate.resolve(strict=True)
            if not source.is_file() or source.suffixes[-2:] != [".nii", ".gz"]:
                raise ValueError(
                    f"Corrected segmentation source must be a NIfTI gzip file: {source}"
                )
            source_hash = sha256_file(source)
            recorded_source_hash = str(row.get("source_sha256", ""))
            expected_source_hash = str(row.get("expected_source_sha256", ""))
            if source_hash != recorded_source_hash or (
                expected_source_hash and source_hash != expected_source_hash
            ):
                raise ValueError(
                    f"hash mismatch for corrected segmentation source: {source}"
                )
            with source.open("rb") as handle:
                if handle.read(2) != b"\x1f\x8b":
                    raise ValueError(
                        "Corrected segmentation source has a .nii.gz name but "
                        f"is not gzip-compressed: {source}"
                    )
            selected = source
        observed[key] = selected
    missing = expected_keys - set(observed)
    if missing:
        raise ValueError(f"Staged dataset is missing inputs: {sorted(missing)}")
    return observed


def build_operational_profile(
    *,
    staged_input_root: Path,
    atlas_root: Path,
    targets_csv: Path,
    output_root: Path,
    cache_root: Path,
    historical_read_only_roots: Iterable[Path],
    simnibs_module: str,
    profile_output: Path,
) -> dict[str, object]:
    """Create a hash-bound profile from the already verified staged dataset."""

    if simnibs_module != EXPECTED_MODULE:
        raise ValueError(
            f"This campaign requires the exact known module {EXPECTED_MODULE}"
        )
    staged_candidate = staged_input_root.expanduser()
    atlas_candidate = atlas_root.expanduser()
    targets_candidate = targets_csv.expanduser()
    if staged_candidate.is_symlink() or atlas_candidate.is_symlink():
        raise ValueError("Staged input and atlas roots cannot be symbolic links")
    if targets_candidate.is_symlink():
        raise FileNotFoundError(f"Missing or unsafe targets.csv: {targets_candidate}")
    staged = staged_candidate.resolve(strict=True)
    atlases = atlas_candidate.resolve(strict=True)
    targets = targets_candidate.resolve(strict=True)
    if not staged.is_dir() or not atlases.is_dir():
        raise ValueError("Staged input and atlas roots must be directories")
    if not targets.is_file() or targets.is_symlink():
        raise FileNotFoundError(f"Missing or unsafe targets.csv: {targets}")
    production = _required_new_root(output_root, "output_root")
    cache = _required_new_root(cache_root, "cache_root")
    if (
        production == cache
        or production.is_relative_to(cache)
        or cache.is_relative_to(production)
    ):
        raise ValueError("output_root and cache_root must be separate")
    profile_destination = profile_output.expanduser().resolve(strict=False)
    if profile_destination.is_relative_to(
        production
    ) or profile_destination.is_relative_to(cache):
        raise ValueError("profile_output must be outside the output and cache roots")
    staged_paths = _read_staged_manifest(staged)

    atlas_paths: dict[str, Path] = {}
    atlas_hashes: dict[str, str] = {}
    segmentation_hashes: dict[str, str] = {}
    subject_inputs: dict[str, dict[str, str]] = {}
    source_image_sha256: dict[str, dict[str, str]] = {}
    for subject in CANONICAL_SUBJECTS:
        atlas_candidate = atlases / f"{subject}.nii.gz"
        if atlas_candidate.is_symlink():
            raise FileNotFoundError(f"Missing or unsafe atlas: {atlas_candidate}")
        atlas = atlas_candidate.resolve(strict=True)
        if not atlas.is_file():
            raise FileNotFoundError(f"Missing or unsafe atlas: {atlas}")
        atlas_paths[subject] = atlas
        atlas_hashes[subject] = sha256_file(atlas)
        segmentation = staged_paths[(subject, "segmentation")]
        segmentation_hashes[subject] = sha256_file(segmentation)
        subject_inputs[subject] = {
            "t1": str(staged_paths[(subject, "t1")]),
            "t2": str(staged_paths[(subject, "t2")]),
            "corrected_segmentation": str(segmentation),
            "atlas": str(atlas),
        }
        source_image_sha256[subject] = {
            "t1": sha256_file(staged_paths[(subject, "t1")]),
            "t2": sha256_file(staged_paths[(subject, "t2")]),
        }

    protected = {
        staged,
        atlases,
        *(
            Path(path).expanduser().resolve(strict=False)
            for path in historical_read_only_roots
        ),
    }
    payload: dict[str, object] = {
        "schema_version": 2,
        "study_config": {
            "schema_version": 2,
            "simnibs_version": "4.6.0",
            "simnibs_module": simnibs_module,
            "segmentation_policy": "reuse_approved_corrected_maps",
            "segmentation_source_version": "4.0.1",
            "subjects": list(CANONICAL_SUBJECTS),
            "targets": list(TARGETS),
            "conditions": list(CONDITIONS),
            "repeat_count": 40,
            "corrected_segmentation_sha256": segmentation_hashes,
            "atlas_sha256": atlas_hashes,
            "targets_csv_sha256": sha256_file(targets),
            "head_mesh_policy": EXPECTED_HEAD_POLICY,
            "electrode_mesh_policy": EXPECTED_ELECTRODE_POLICY,
            "authoritative_field_format": "native_msh",
            "nifti_role": "derived_qc",
        },
        "output_root": str(production),
        "cache_root": str(cache),
        "targets_csv": str(targets),
        "montage_presets": {
            "left_hippocampus": "left-hippocampus",
            "right_m1": "right-m1",
        },
        "subject_inputs": subject_inputs,
        "source_image_sha256": source_image_sha256,
        "historical_read_only_roots": sorted(map(str, protected)),
    }
    _atomic_json(profile_destination, payload)
    profile = load_profile(profile_destination)
    verification = verify_profile_source_inputs(profile)
    return {
        "schema_version": 2,
        "status": "ready",
        "profile": str(profile_destination),
        "profile_sha256": sha256_file(profile_destination),
        "verified_staged_files": len(staged_paths),
        "verified_atlases": len(atlas_paths),
        "targets_csv_sha256": profile.study_config.targets_csv_sha256,
        "source_verification": verification,
        "simulations": profile.study_config.expected_simulations,
        "component_solves": profile.study_config.expected_component_solves,
        "source_outputs_modified": False,
    }


def _runtime_capabilities(temporary_root: Path) -> dict[str, object]:
    import nibabel  # noqa: F401
    import scipy  # noqa: F401
    import simnibs
    from simnibs import mesh_io
    from simnibs.simulation import fem

    charm = shutil.which("charm")
    meshmesh = shutil.which("meshmesh")
    if charm is None:
        raise RuntimeError("The loaded SimNIBS runtime does not provide charm")
    if meshmesh is None:
        raise RuntimeError("The loaded SimNIBS runtime does not provide meshmesh")
    value = np.nextafter(np.float64(1.0), np.float64(2.0))
    nodes = mesh_io.Nodes(
        np.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    )
    elements = mesh_io.Elements(tetrahedra=np.asarray([[1, 2, 3, 4]], dtype=np.int32))
    mesh = mesh_io.Msh(nodes=nodes, elements=elements)
    mesh.elmdata.append(
        mesh_io.ElementData(
            np.asarray([value], dtype=np.float64), name="probe", mesh=mesh
        )
    )
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="repv2-msh-probe-", dir=temporary_root
    ) as directory:
        mesh_path = Path(directory) / "probe.msh"
        mesh_io.write_msh(mesh, str(mesh_path), mode="binary")
        observed = np.asarray(mesh_io.read_msh(str(mesh_path)).field["probe"].value)
    round_trip = (
        observed.dtype == np.dtype(np.float64)
        and observed.shape == (1,)
        and np.array_equal(
            observed.view(np.uint64), np.asarray([value]).view(np.uint64)
        )
    )
    return {
        "simnibs_version": str(simnibs.__version__),
        "scientific_python_ready": True,
        "meshing_api": callable(getattr(mesh_io, "write_msh", None)),
        "fem_tdcs_api": callable(getattr(fem, "tdcs", None)),
        "native_msh_float64_round_trip": bool(round_trip),
        "charm_executable": charm,
        "meshmesh_executable": meshmesh,
        "python_executable": sys.executable,
    }


def _nearest_existing_parent(path: Path) -> Path:
    candidate = path
    while not candidate.exists():
        if candidate.parent == candidate:
            raise FileNotFoundError(f"No existing parent for {path}")
        candidate = candidate.parent
    return candidate


def probe_runtime(
    *, profile_path: Path, evidence_output: Path, required_storage_bytes: int
) -> dict[str, object]:
    """Probe the loaded runtime and write evidence consumed by preflight."""

    if required_storage_bytes <= 0:
        raise ValueError("required_storage_bytes must be positive")
    profile_path = profile_path.expanduser().resolve(strict=True)
    profile = load_profile(profile_path)
    evidence_destination = evidence_output.expanduser().resolve(strict=False)
    if evidence_destination.is_relative_to(
        profile.output_root
    ) or evidence_destination.is_relative_to(profile.cache_root):
        raise ValueError("evidence_output must be outside the output and cache roots")
    loaded_modules = tuple(
        value for value in os.environ.get("LOADEDMODULES", "").split(":") if value
    )
    if profile.study_config.simnibs_module not in loaded_modules:
        raise RuntimeError(
            "Loaded module identity does not contain "
            f"{profile.study_config.simnibs_module}: {loaded_modules}"
        )
    source_verification = verify_profile_source_inputs(profile)
    capabilities = _runtime_capabilities(evidence_destination.parent)
    if capabilities["simnibs_version"] != profile.study_config.simnibs_version:
        raise RuntimeError(
            "Loaded SimNIBS version differs from the operational profile: "
            f"{capabilities['simnibs_version']}"
        )
    storage_root = _nearest_existing_parent(profile.output_root.parent)
    available = int(shutil.disk_usage(storage_root).free)
    runtime_ready = all(
        capabilities.get(key) is True
        for key in (
            "scientific_python_ready",
            "meshing_api",
            "fem_tdcs_api",
            "native_msh_float64_round_trip",
        )
    )
    payload: dict[str, object] = {
        "schema_version": 2,
        "status": (
            "ready"
            if available >= required_storage_bytes and runtime_ready
            else "blocked"
        ),
        "operational_profile": str(profile_path),
        "operational_profile_sha256": sha256_file(profile_path),
        "code_commit": current_code_commit(),
        "simnibs_module": profile.study_config.simnibs_module,
        **capabilities,
        "input_hashes_valid": source_verification["status"] == "verified",
        "available_storage_bytes": available,
        "required_storage_bytes": int(required_storage_bytes),
        "storage_root": str(storage_root.resolve()),
        "simulations": profile.study_config.expected_simulations,
        "component_solves": profile.study_config.expected_component_solves,
        "source_outputs_modified": False,
    }
    _atomic_json(evidence_destination, payload)
    return payload
