"""One-per-subject CHARM 4.6 registration and EEG-position scaffold."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from .inventory import sha256_file


CommandRunner = Callable[[list[str], Path], None]
MeshValidator = Callable[[Path], dict[str, object]]


def _run_command(command: list[str], cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def _validate_mesh(path: Path) -> dict[str, object]:
    from simnibs import mesh_io

    mesh = mesh_io.read_msh(str(path))
    nodes = np.asarray(mesh.nodes.node_coord, dtype=np.float64)
    element_types = np.asarray(mesh.elm.elm_type)
    tags = np.asarray(mesh.elm.tag1)
    tetrahedra = element_types == 4
    tissue_tags = sorted(int(value) for value in np.unique(tags[tetrahedra]))
    if (
        nodes.ndim != 2
        or nodes.shape[1] != 3
        or len(nodes) == 0
        or not np.isfinite(nodes).all()
        or not np.any(tetrahedra)
        or not {1, 2, 3}.issubset(tissue_tags)
    ):
        raise ValueError(
            f"Corrected-label validation mesh failed structural QC: {path}"
        )
    extent = np.ptp(nodes, axis=0)
    maximum_extent = float(np.max(extent))
    if not np.isfinite(maximum_extent) or maximum_extent < 100.0:
        raise ValueError(
            f"Corrected-label validation mesh has implausible extent: {path}"
        )
    return {
        "nodes": int(len(nodes)),
        "tetrahedra": int(np.count_nonzero(tetrahedra)),
        "tissue_tags": tissue_tags,
        "maximum_extent_mm": maximum_extent,
    }


def _atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _verify_source(path: Path, expected_hash: str, label: str) -> str:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Missing or unsafe {label}: {path}")
    observed = sha256_file(path)
    if observed != expected_hash:
        raise ValueError(f"{label} hash mismatch: {observed} != {expected_hash}")
    return observed


def _copy_verified(source: Path, destination: Path, expected_hash: str) -> None:
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    temporary.unlink(missing_ok=True)
    try:
        shutil.copyfile(source, temporary)
        observed = sha256_file(temporary)
        if observed != expected_hash:
            raise ValueError(
                f"corrected segmentation copy hash mismatch: {observed} != {expected_hash}"
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _cap_names(path: Path) -> set[str]:
    names: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if row:
                names.add(row[-1].strip())
    return names


def _new_scaffold_attempt(scaffold_root: Path) -> tuple[int, Path]:
    if scaffold_root.is_symlink():
        raise RuntimeError(f"Scaffold root cannot be a symbolic link: {scaffold_root}")
    if scaffold_root.exists():
        unexpected = [
            child
            for child in scaffold_root.iterdir()
            if child.name not in {"attempts", "scaffold_manifest.json"}
        ]
        if unexpected:
            raise RuntimeError(
                "Refusing unexpected incomplete scaffold output: "
                + ", ".join(str(path) for path in unexpected)
            )
    scaffold_root.mkdir(parents=True, exist_ok=True)
    attempts_root = scaffold_root / "attempts"
    if attempts_root.is_symlink():
        raise RuntimeError(
            f"Scaffold attempts root cannot be a symbolic link: {attempts_root}"
        )
    attempts_root.mkdir(exist_ok=True)
    observed: list[int] = []
    for child in attempts_root.iterdir():
        suffix = child.name.removeprefix("attempt_")
        if (
            child.is_symlink()
            or not child.is_dir()
            or not child.name.startswith("attempt_")
            or not suffix.isdigit()
        ):
            raise RuntimeError(f"Unexpected scaffold attempt entry: {child}")
        observed.append(int(suffix))
    attempt = max(observed, default=0) + 1
    attempt_root = attempts_root / f"attempt_{attempt:03d}"
    attempt_root.mkdir()
    return attempt, attempt_root


def _validate_existing_receipt(
    path: Path,
    *,
    subject: str,
    source_hashes: Mapping[str, str],
    required_electrodes: Sequence[str],
) -> dict[str, object] | None:
    if not path.is_file() or path.is_symlink():
        return None
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict):
        return None
    if (
        receipt.get("status") != "ready"
        or receipt.get("schema_version") != 3
        or receipt.get("subject") != subject
        or receipt.get("simnibs_version") != "4.6.0"
        or receipt.get("segmentation_policy") != "reuse_approved_corrected_maps"
        or receipt.get("segmentation_source_version") != "4.0.1"
        or receipt.get("source_hashes") != dict(source_hashes)
        or receipt.get("generated_segmentation_authoritative") is not False
        or receipt.get("generated_segmentation_role")
        != "bootstrap_only_replaced_before_meshing"
        or receipt.get("eeg_cap_geometry_policy")
        != "generated_after_corrected_label_install"
        or receipt.get("eeg_cap_generation_label_sha256")
        != receipt.get("authoritative_meshing_label_sha256")
        or receipt.get("installed_corrected_label_sha256")
        != receipt.get("authoritative_meshing_label_sha256")
        or receipt.get("required_electrodes") != sorted(set(required_electrodes))
        or receipt.get("temporary_mesh_removed") is not True
        or not isinstance(receipt.get("temporary_mesh_bytes_before_removal"), int)
        or receipt.get("temporary_mesh_bytes_before_removal", 0) <= 0
        or len(str(receipt.get("temporary_mesh_sha256_before_removal", ""))) != 64
        or receipt.get("source_outputs_modified") is not False
    ):
        return None
    attempt = int(receipt.get("attempt", -1))
    expected_attempt_root = path.parent / "attempts" / f"attempt_{attempt:03d}"
    if (
        attempt < 1
        or Path(str(receipt.get("attempt_root", ""))).resolve()
        != expected_attempt_root.resolve()
        or not expected_attempt_root.is_dir()
        or expected_attempt_root.is_symlink()
    ):
        return None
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
            return None
    mesh_qc = receipt.get("corrected_label_mesh_qc")
    if (
        receipt.get("corrected_label_validation_role")
        != "temporary_charm_mesh_removed_not_simulated"
        or not isinstance(mesh_qc, Mapping)
        or int(mesh_qc.get("nodes", 0)) <= 0
        or int(mesh_qc.get("tetrahedra", 0)) <= 0
        or not {1, 2, 3}.issubset(
            {int(value) for value in mesh_qc.get("tissue_tags", [])}
        )
    ):
        return None
    temporary_mesh = Path(str(receipt.get("temporary_mesh_path", "")))
    if temporary_mesh.exists() or temporary_mesh.is_symlink():
        return None
    try:
        if not set(required_electrodes).issubset(
            _cap_names(Path(str(receipt["eeg_cap"])))
        ):
            return None
    except (FileNotFoundError, OSError, UnicodeError, csv.Error):
        return None
    return receipt


def prepare_subject_scaffold(
    *,
    subject: str,
    t1_path: Path,
    t2_path: Path,
    corrected_segmentation: Path,
    scaffold_root: Path,
    expected_hashes: Mapping[Path, str],
    command_runner: CommandRunner = _run_command,
    mesh_validator: MeshValidator = _validate_mesh,
    nthreads: int = 8,
    required_electrodes: Sequence[str] = (),
) -> dict[str, object]:
    """Build one corrected-label CHARM scaffold, never a study repeat mesh."""

    if nthreads < 1:
        raise ValueError("meshmesh nthreads must be positive")
    sources = (t1_path, t2_path, corrected_segmentation)
    observed_sources = {
        str(path.resolve()): _verify_source(
            path,
            str(expected_hashes.get(path, "")),
            (
                "T1"
                if path == t1_path
                else "T2" if path == t2_path else "corrected segmentation"
            ),
        )
        for path in sources
    }
    receipt_path = scaffold_root / "scaffold_manifest.json"
    required = sorted(set(required_electrodes))
    if not required:
        raise ValueError("required_electrodes must contain the configured montages")
    existing = _validate_existing_receipt(
        receipt_path,
        subject=subject,
        source_hashes=observed_sources,
        required_electrodes=required,
    )
    if existing is not None:
        return {**existing, "resumed_valid_output": True}
    attempt, attempt_root = _new_scaffold_attempt(scaffold_root)
    segmentation_command = [
        "charm",
        subject,
        str(t1_path),
        str(t2_path),
        "--registerT2",
        "--initatlas",
        "--segment",
        "--forceqform",
    ]
    command_runner(segmentation_command, attempt_root)
    m2m = attempt_root / f"m2m_{subject}"
    installed_label = m2m / "label_prep" / "tissue_labeling_upsampled.nii.gz"
    eeg_cap = m2m / "eeg_positions" / "EEG10-10_UI_Jurak_2007.csv"
    if not installed_label.is_file() or installed_label.is_symlink():
        raise FileNotFoundError(
            f"CHARM did not create its label scaffold: {installed_label}"
        )
    generated_label_sha256 = sha256_file(installed_label)
    corrected_sha256 = observed_sources[str(corrected_segmentation.resolve())]
    _copy_verified(corrected_segmentation, installed_label, corrected_sha256)

    temporary_mesh = m2m / f"{subject}.msh"
    temporary_mesh.unlink(missing_ok=True)
    temporary_mesh_command = ["charm", subject, "--mesh"]
    command_runner(temporary_mesh_command, attempt_root)
    if sha256_file(installed_label) != corrected_sha256:
        temporary_mesh.unlink(missing_ok=True)
        raise RuntimeError("temporary scaffold meshing changed corrected segmentation")
    if not temporary_mesh.is_file() or temporary_mesh.stat().st_size <= 0:
        raise FileNotFoundError(
            f"CHARM did not create its corrected-label temporary mesh: {temporary_mesh}"
        )
    if not eeg_cap.is_file() or eeg_cap.is_symlink() or eeg_cap.stat().st_size <= 0:
        temporary_mesh.unlink(missing_ok=True)
        raise FileNotFoundError(f"CHARM did not create its EEG scaffold: {eeg_cap}")
    missing = sorted(set(required) - _cap_names(eeg_cap))
    if missing:
        temporary_mesh.unlink(missing_ok=True)
        raise ValueError("scaffold EEG cap lacks: " + ",".join(missing))
    mesh_qc = mesh_validator(temporary_mesh)
    if (
        int(mesh_qc.get("nodes", 0)) <= 0
        or int(mesh_qc.get("tetrahedra", 0)) <= 0
        or not {1, 2, 3}.issubset(
            {int(value) for value in mesh_qc.get("tissue_tags", [])}
        )
    ):
        temporary_mesh.unlink(missing_ok=True)
        raise ValueError("Corrected-label validation mesh QC is incomplete")
    temporary_mesh_bytes = temporary_mesh.stat().st_size
    temporary_mesh_sha256 = sha256_file(temporary_mesh)
    temporary_mesh.unlink()
    receipt: dict[str, object] = {
        "schema_version": 3,
        "status": "ready",
        "simnibs_version": "4.6.0",
        "segmentation_policy": "reuse_approved_corrected_maps",
        "segmentation_source_version": "4.0.1",
        "subject": subject,
        "attempt": attempt,
        "attempt_root": str(attempt_root.resolve()),
        "source_hashes": observed_sources,
        "segmentation_command": segmentation_command,
        "temporary_mesh_command": temporary_mesh_command,
        "generated_label_sha256_before_corrected_install": generated_label_sha256,
        "generated_segmentation_authoritative": False,
        "generated_segmentation_role": "bootstrap_only_replaced_before_meshing",
        "authoritative_meshing_label": str(corrected_segmentation.resolve()),
        "authoritative_meshing_label_sha256": corrected_sha256,
        "installed_corrected_label": str(installed_label.resolve()),
        "installed_corrected_label_sha256": sha256_file(installed_label),
        "eeg_cap": str(eeg_cap.resolve()),
        "eeg_cap_sha256": sha256_file(eeg_cap),
        "eeg_cap_generation_label_sha256": corrected_sha256,
        "eeg_cap_geometry_policy": "generated_after_corrected_label_install",
        "required_electrodes": required,
        "temporary_mesh_path": str(temporary_mesh.resolve()),
        "temporary_mesh_bytes_before_removal": temporary_mesh_bytes,
        "temporary_mesh_sha256_before_removal": temporary_mesh_sha256,
        "temporary_mesh_removed": not temporary_mesh.exists(),
        "corrected_label_mesh_qc": mesh_qc,
        "corrected_label_validation_role": (
            "temporary_charm_mesh_removed_not_simulated"
        ),
        "source_outputs_modified": False,
    }
    _atomic_json(receipt_path, receipt)
    return {**receipt, "manifest_path": str(receipt_path.resolve())}
