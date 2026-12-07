"""Fail-closed operational profile for the harmonised v3 fixed replacement."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Mapping

from .config import CANONICAL_SUBJECTS, TARGETS


WORKFLOW = "simnibs326_exact_fixed_geometry_v1"
SIMNIBS_VERSION = "3.2.6"
SIMNIBS_MODULE = "SimNIBS/3.2.6-foss-2023a"
SOURCE_BACKEND = "simnibs-3.2.6-harmonized-corrected-label-v2"
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _sha256(value: object, label: str) -> str:
    text = str(value)
    if SHA256.fullmatch(text) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return text


def _operational_root(
    value: object, label: str, *, require_new: bool
) -> Path:
    raw = str(value).strip()
    path = Path(raw).expanduser()
    if not raw or not path.is_absolute():
        raise ValueError(f"{label} must be a non-blank absolute path")
    if path.is_symlink():
        raise ValueError(f"{label} cannot be a symbolic link: {path}")
    if require_new and path.exists():
        raise ValueError(f"{label} must be new and isolated: {path}")
    if not require_new and path.exists() and not path.is_dir():
        raise ValueError(f"{label} must be a directory when it exists: {path}")
    return path.resolve(strict=False)


def _read_only_path(value: object, label: str) -> Path:
    raw = str(value).strip()
    path = Path(raw).expanduser()
    if not raw or not path.is_absolute():
        raise ValueError(f"{label} must be a non-blank absolute path")
    return path.resolve(strict=False)


def _overlap(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


@dataclass(frozen=True)
class V3FixedProfile:
    schema_version: int
    workflow: str
    simnibs_version: str
    simnibs_module: str
    source_backend: str
    subjects: tuple[str, ...]
    targets: tuple[str, ...]
    repeat_count: int
    dataset_root: Path
    dataset_completion_receipt_sha256: str
    selection_receipt: Path
    selection_receipt_sha256: str
    selection_tables: dict[str, Path]
    geometry_audit_table: Path
    atlas_paths: dict[str, Path]
    atlas_sha256: dict[str, str]
    cache_root: Path
    output_root: Path
    campaign_root: Path
    log_root: Path

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, object],
        *,
        require_new_roots: bool = True,
    ) -> "V3FixedProfile":
        if int(payload.get("schema_version", -1)) != 1:
            raise ValueError("schema_version must be 1")
        if str(payload.get("workflow", "")) != WORKFLOW:
            raise ValueError(f"workflow must be {WORKFLOW}")
        if str(payload.get("simnibs_version", "")) != SIMNIBS_VERSION:
            raise ValueError("v3 fixed replacement requires SimNIBS 3.2.6")
        if str(payload.get("simnibs_module", "")) != SIMNIBS_MODULE:
            raise ValueError(f"simnibs_module must be {SIMNIBS_MODULE}")
        if str(payload.get("source_backend", "")) != SOURCE_BACKEND:
            raise ValueError(f"source_backend must be {SOURCE_BACKEND}")
        subjects = tuple(map(str, payload.get("subjects", ())))
        if subjects != CANONICAL_SUBJECTS:
            raise ValueError("subjects must equal the canonical cohort")
        targets = tuple(map(str, payload.get("targets", ())))
        if targets != TARGETS:
            raise ValueError(f"targets must equal {TARGETS}")
        repeat_count = int(payload.get("repeat_count", -1))
        if repeat_count != 40:
            raise ValueError("repeat_count must be 40")
        raw_tables = payload.get("selection_tables")
        if not isinstance(raw_tables, Mapping) or set(raw_tables) != set(TARGETS):
            raise ValueError("selection_tables must contain both targets exactly")
        raw_geometry_audit = str(payload.get("geometry_audit_table", "")).strip()
        if not raw_geometry_audit:
            raise ValueError("geometry_audit_table is required")
        raw_atlases = payload.get("atlas_paths")
        raw_atlas_hashes = payload.get("atlas_sha256")
        if (
            not isinstance(raw_atlases, Mapping)
            or set(raw_atlases) != set(CANONICAL_SUBJECTS)
            or not isinstance(raw_atlas_hashes, Mapping)
            or set(raw_atlas_hashes) != set(CANONICAL_SUBJECTS)
        ):
            raise ValueError("atlas_paths and atlas_sha256 must cover the canonical cohort")
        dataset_root = _read_only_path(
            payload.get("dataset_root", ""), "dataset_root"
        )
        selection_receipt = _read_only_path(
            payload.get("selection_receipt", ""), "selection_receipt"
        )
        selection_tables = {
            target: _read_only_path(
                raw_tables[target], f"selection_tables[{target}]"
            )
            for target in TARGETS
        }
        geometry_audit_table = _read_only_path(
            raw_geometry_audit, "geometry_audit_table"
        )
        atlas_paths = {
            subject: _read_only_path(
                raw_atlases[subject], f"atlas_paths[{subject}]"
            )
            for subject in CANONICAL_SUBJECTS
        }
        roots = {
            label: _operational_root(
                payload.get(label, ""), label, require_new=require_new_roots
            )
            for label in ("cache_root", "output_root", "campaign_root", "log_root")
        }
        root_values = list(roots.items())
        for index, (left_name, left) in enumerate(root_values):
            for right_name, right in root_values[index + 1 :]:
                if _overlap(left, right):
                    raise ValueError(
                        f"{left_name} and {right_name} must be new and isolated"
                    )
            read_only_inputs = (
                dataset_root,
                selection_receipt,
                *selection_tables.values(),
                geometry_audit_table,
                *atlas_paths.values(),
            )
            if any(_overlap(left, source) for source in read_only_inputs):
                raise ValueError(f"{left_name} overlaps a read-only input")
        return cls(
            schema_version=1,
            workflow=WORKFLOW,
            simnibs_version=SIMNIBS_VERSION,
            simnibs_module=SIMNIBS_MODULE,
            source_backend=SOURCE_BACKEND,
            subjects=subjects,
            targets=targets,
            repeat_count=repeat_count,
            dataset_root=dataset_root,
            dataset_completion_receipt_sha256=_sha256(
                payload.get("dataset_completion_receipt_sha256"),
                "dataset_completion_receipt_sha256",
            ),
            selection_receipt=selection_receipt,
            selection_receipt_sha256=_sha256(
                payload.get("selection_receipt_sha256"),
                "selection_receipt_sha256",
            ),
            selection_tables=selection_tables,
            geometry_audit_table=geometry_audit_table,
            atlas_paths=atlas_paths,
            atlas_sha256={
                subject: _sha256(
                    raw_atlas_hashes[subject], f"atlas_sha256[{subject}]"
                )
                for subject in CANONICAL_SUBJECTS
            },
            cache_root=roots["cache_root"],
            output_root=roots["output_root"],
            campaign_root=roots["campaign_root"],
            log_root=roots["log_root"],
        )

    @property
    def cache_tasks(self) -> int:
        return len(self.subjects) * len(self.targets)

    @property
    def expected_simulations(self) -> int:
        return self.cache_tasks * self.repeat_count

    @property
    def expected_component_solves(self) -> int:
        return self.expected_simulations * 2


def load_v3_fixed_profile(
    path: Path, *, require_new_roots: bool = True
) -> V3FixedProfile:
    candidate = path.expanduser()
    if candidate.is_symlink() or not candidate.is_file():
        raise FileNotFoundError(f"Missing or unsafe v3 fixed profile: {candidate}")
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Unreadable v3 fixed profile: {candidate}") from error
    if not isinstance(payload, Mapping):
        raise ValueError(f"V3 fixed profile must contain a JSON object: {candidate}")
    return V3FixedProfile.from_mapping(
        payload, require_new_roots=require_new_roots
    )
