from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from ti_current_repair.repeatability_v2.campaign import (
    build_operational_profile,
    probe_runtime,
)
from ti_current_repair.repeatability_v2.config import CANONICAL_SUBJECTS
from ti_current_repair.repeatability_v2.profile import load_profile


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _staged_inputs(
    root: Path, *, compressed_segmentation_source: bool = False
) -> tuple[Path, Path, Path]:
    staged = root / "staged"
    atlas_root = root / "atlases"
    targets = root / "targets.csv"
    targets.write_text("targets", encoding="utf-8")
    rows: list[dict[str, object]] = []
    for subject in CANONICAL_SUBJECTS:
        anat = staged / subject / "anat"
        anat.mkdir(parents=True, exist_ok=True)
        for kind, suffix in (
            ("t1", "_T1w.nii"),
            ("t2", "_T2w.nii"),
            ("segmentation", "_T1w_ras_1mm_T1andT2_masks.nii"),
        ):
            destination = anat / f"{subject}{suffix}"
            payload = f"{kind}-{subject}".encode()
            destination.write_bytes(payload)
            source = f"/source/{subject}/{kind}"
            source_hash = _sha(destination)
            transform = "copy"
            if kind == "segmentation" and compressed_segmentation_source:
                source_path = root / "source" / subject / "corrected.nii.gz"
                source_path.parent.mkdir(parents=True, exist_ok=True)
                with gzip.GzipFile(source_path, "wb", mtime=0) as handle:
                    handle.write(payload)
                source = str(source_path)
                source_hash = _sha(source_path)
                transform = "gunzip"
            relative = destination.relative_to(staged)
            rows.append(
                {
                    "subject": subject,
                    "kind": kind,
                    "source": source,
                    "source_sha256": source_hash,
                    "expected_source_sha256": source_hash,
                    "transform": transform,
                    "destination": str(relative),
                    "size_bytes": destination.stat().st_size,
                    "sha256": _sha(destination),
                    "provenance_record": f"/source/{subject}.json",
                }
            )
        atlas = atlas_root / f"{subject}.nii.gz"
        atlas.parent.mkdir(parents=True, exist_ok=True)
        atlas.write_text(f"atlas-{subject}", encoding="utf-8")
    with (staged / "dataset_manifest.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    (staged / "dataset_metadata.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_layout": "final132-scaffold",
                "subject_count": 10,
                "required_file_count": 30,
                "source_hashes_verified": True,
                "subjects": list(CANONICAL_SUBJECTS),
            }
        ),
        encoding="utf-8",
    )
    return staged, atlas_root, targets


def test_profile_uses_verified_gzip_corrected_map_source(tmp_path: Path) -> None:
    staged, atlas_root, targets = _staged_inputs(
        tmp_path, compressed_segmentation_source=True
    )
    profile_path = tmp_path / "campaign" / "operational_profile.json"

    build_operational_profile(
        staged_input_root=staged,
        atlas_root=atlas_root,
        targets_csv=targets,
        output_root=tmp_path / "production",
        cache_root=tmp_path / "cache",
        historical_read_only_roots=(tmp_path / "historical",),
        simnibs_module="SimNIBS/4.6.0-foss-2025b",
        profile_output=profile_path,
    )

    profile = load_profile(profile_path)
    subject = CANONICAL_SUBJECTS[0]
    corrected = profile.subject_inputs[subject].corrected_segmentation
    expected = (tmp_path / "source" / subject / "corrected.nii.gz").resolve()

    assert corrected == expected
    assert corrected.read_bytes()[:2] == b"\x1f\x8b"
    assert profile.study_config.corrected_segmentation_sha256[subject] == _sha(
        expected
    )


def test_build_profile_from_verified_staging_manifest(tmp_path: Path) -> None:
    staged, atlas_root, targets = _staged_inputs(tmp_path)
    profile_path = tmp_path / "campaign" / "operational_profile.json"

    result = build_operational_profile(
        staged_input_root=staged,
        atlas_root=atlas_root,
        targets_csv=targets,
        output_root=tmp_path / "production",
        cache_root=tmp_path / "cache",
        historical_read_only_roots=(tmp_path / "historical",),
        simnibs_module="SimNIBS/4.6.0-foss-2025b",
        profile_output=profile_path,
    )

    assert result["status"] == "ready"
    assert result["verified_staged_files"] == 30
    assert result["verified_atlases"] == 10
    profile = load_profile(profile_path)
    assert profile.study_config.expected_simulations == 1600
    assert profile.study_config.expected_component_solves == 3200
    assert profile.subject_inputs[CANONICAL_SUBJECTS[0]].t1.is_file()
    assert not profile.output_root.exists()
    assert not profile.cache_root.exists()


def test_profile_builder_rejects_tampered_staged_input(tmp_path: Path) -> None:
    staged, atlas_root, targets = _staged_inputs(tmp_path)
    subject = CANONICAL_SUBJECTS[0]
    (staged / subject / "anat" / f"{subject}_T1w.nii").write_text(
        "tampered", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="hash mismatch"):
        build_operational_profile(
            staged_input_root=staged,
            atlas_root=atlas_root,
            targets_csv=targets,
            output_root=tmp_path / "production",
            cache_root=tmp_path / "cache",
            historical_read_only_roots=(tmp_path / "historical",),
            simnibs_module="SimNIBS/4.6.0-foss-2025b",
            profile_output=tmp_path / "profile.json",
        )


def test_runtime_probe_binds_real_profile_scope_and_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged, atlas_root, targets = _staged_inputs(tmp_path)
    profile_path = tmp_path / "campaign" / "operational_profile.json"
    build_operational_profile(
        staged_input_root=staged,
        atlas_root=atlas_root,
        targets_csv=targets,
        output_root=tmp_path / "production",
        cache_root=tmp_path / "cache",
        historical_read_only_roots=(tmp_path / "historical",),
        simnibs_module="SimNIBS/4.6.0-foss-2025b",
        profile_output=profile_path,
    )
    monkeypatch.setenv("LOADEDMODULES", "SimNIBS/4.6.0-foss-2025b")
    monkeypatch.setattr(
        "ti_current_repair.repeatability_v2.campaign._runtime_capabilities",
        lambda temporary_root: {
            "simnibs_version": "4.6.0",
            "scientific_python_ready": True,
            "meshing_api": True,
            "fem_tdcs_api": True,
            "native_msh_float64_round_trip": True,
        },
    )
    monkeypatch.setattr(
        "ti_current_repair.repeatability_v2.campaign.shutil.disk_usage",
        lambda path: type("Usage", (), {"free": 20_000})(),
    )
    evidence_path = tmp_path / "campaign" / "runtime_evidence.json"

    result = probe_runtime(
        profile_path=profile_path,
        evidence_output=evidence_path,
        required_storage_bytes=10_000,
    )

    assert result["status"] == "ready"
    assert result["simnibs_module"] == "SimNIBS/4.6.0-foss-2025b"
    assert result["input_hashes_valid"] is True
    assert result["available_storage_bytes"] == 20_000
    assert result["required_storage_bytes"] == 10_000
    assert json.loads(evidence_path.read_text(encoding="utf-8")) == result
