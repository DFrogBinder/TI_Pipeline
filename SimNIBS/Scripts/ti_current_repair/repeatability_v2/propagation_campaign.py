"""Discovery, validation and task normalization for CHARM mesh propagation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

from CamCan_Experiment.charm_mesh_campaign.tasks import read_task_manifest

from ti_current_repair.stimulation_config import resolve_confirmed_stimulation

from .execution import ExistingHeadTask, run_existing_head_task
from .propagation_config import PropagationConfig
from .simnibs_adapter import SimNIBS46RemeshAdapter


TASK_FIELDS = (
    "task_id",
    "subject_id",
    "realization_id",
    "target",
    "montage_preset",
    "mesh_path",
    "mesh_sha256",
    "label_path",
    "label_sha256",
    "atlas_path",
    "atlas_sha256",
    "eeg_cap_path",
    "eeg_cap_sha256",
    "task_root",
    "config_sha256",
    "status",
)

IMPLEMENTATION_FILES = (
    "propagation_config.py",
    "propagation_campaign.py",
    "propagation_analysis.py",
    "propagation_submit.py",
    "propagation_cli.py",
    "execution.py",
    "simnibs_adapter.py",
    "native_pipeline.py",
)


@dataclass(frozen=True)
class PropagationTask:
    task_id: int
    subject_id: str
    realization_id: str
    target: str
    montage_preset: str
    mesh_path: Path
    mesh_sha256: str
    label_path: Path
    label_sha256: str
    atlas_path: Path
    atlas_sha256: str
    eeg_cap_path: Path
    eeg_cap_sha256: str
    task_root: Path
    config_sha256: str
    status: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def implementation_sha256() -> str:
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in IMPLEMENTATION_FILES:
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"Missing or unsafe propagation implementation: {path}")
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _read_json(path: Path, label: str) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Missing or unsafe {label}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Unreadable {label}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return value


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def _safe_source(path: Path, label: str) -> Path:
    if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"Missing, empty or unsafe {label}: {path}")
    return path


def _claim_output(config: PropagationConfig) -> Path:
    root = config.output.root
    owner_path = root / "campaign" / "owner.json"
    if root.is_symlink():
        raise ValueError(f"Propagation output root cannot be a symlink: {root}")
    if root.exists():
        if owner_path.is_file() and not owner_path.is_symlink():
            owner = _read_json(owner_path, "propagation output owner")
            expected = {
                "status": "owned",
                "workflow": "uncorrected_charm_propagation",
                "campaign_id": config.campaign_id,
                "config_sha256": config.sha256,
                "output_root": str(root),
                "source_outputs_modified": False,
            }
            if any(owner.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Propagation output root ownership differs: {root}")
            return owner_path
        if any(root.iterdir()):
            raise ValueError(f"Propagation output root is not owned: {root}")
    root.mkdir(parents=True, exist_ok=True)
    _atomic_text(
        owner_path,
        json.dumps(
            {
                "schema_version": 1,
                "status": "owned",
                "workflow": "uncorrected_charm_propagation",
                "created_utc": datetime.now(timezone.utc)
                .replace(microsecond=0)
                .isoformat(),
                "campaign_id": config.campaign_id,
                "config_path": str(config.source_path),
                "config_sha256": config.sha256,
                "output_root": str(root),
                "mesh_campaign_root": str(config.input.mesh_campaign_root),
                "historical_collection_root": str(
                    config.input.historical_collection_root
                ),
                "source_outputs_modified": False,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )
    return owner_path


def _normalized_version(value: object) -> str:
    text = str(value).strip().lower().removeprefix("simnibs")
    return text.split("+")[0].strip(" -_")


def _validate_mesh_result(config: PropagationConfig, mesh_task: object) -> str:
    result = _read_json(mesh_task.result_path, "mesh result")
    expected = {
        "status": "complete",
        "subject": mesh_task.subject_id,
        "realization_id": mesh_task.realization_id,
        "task_key": mesh_task.task_key,
        "config_sha256": mesh_task.config_sha256,
        "label_sha256_after": mesh_task.label_sha256,
        "mesh_path": str(mesh_task.mesh_path),
        "expected_simnibs_version": config.software.expected_version,
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(
                f"Mesh result {key} differs for {mesh_task.task_key}: "
                f"{result.get(key)!r} != {value!r}"
            )
    _safe_source(mesh_task.mesh_path, "mesh")
    if result.get("mesh_bytes") != mesh_task.mesh_path.stat().st_size:
        raise ValueError(f"Mesh byte count differs for {mesh_task.task_key}")
    observed = _sha256(mesh_task.mesh_path)
    if result.get("mesh_sha256") != observed:
        raise ValueError(f"Mesh SHA-256 differs for {mesh_task.task_key}")
    if _normalized_version(result.get("simnibs_version")) != _normalized_version(
        config.software.expected_version
    ):
        raise ValueError(f"Mesh SimNIBS version differs for {mesh_task.task_key}")
    if _sha256(mesh_task.label_path) != mesh_task.label_sha256:
        raise ValueError(f"Label SHA-256 differs for {mesh_task.task_key}")
    return observed


def _build_tasks(config: PropagationConfig) -> tuple[PropagationTask, ...]:
    preflight = _read_json(config.input.mesh_preflight_summary, "mesh preflight")
    expected_preflight = {
        "status": "ready",
        "tasks": config.execution.expected_meshes,
        "tasks_expected": config.execution.expected_meshes,
        "ready": config.execution.expected_meshes,
        "blocked": 0,
        "simulation_requested": False,
    }
    for key, expected in expected_preflight.items():
        if preflight.get(key) != expected:
            raise ValueError(
                f"Mesh preflight {key} differs: {preflight.get(key)!r} != {expected!r}"
            )
    mesh_tasks = read_task_manifest(config.input.mesh_task_manifest)
    if len(mesh_tasks) != config.execution.expected_meshes:
        raise ValueError(
            f"Mesh task manifest has {len(mesh_tasks)} rows; expected "
            f"{config.execution.expected_meshes}"
        )
    by_subject: dict[str, object] = {}
    for mesh_task in mesh_tasks:
        if mesh_task.realization_id != config.input.mesh_realization_id:
            raise ValueError(
                f"Unexpected mesh realization for {mesh_task.subject_id}: "
                f"{mesh_task.realization_id}"
            )
        if mesh_task.subject_id in by_subject:
            raise ValueError(f"Duplicate mesh subject: {mesh_task.subject_id}")
        if mesh_task.status != "ready":
            raise ValueError(f"Mesh task is not ready: {mesh_task.task_key}")
        if mesh_task.config_sha256 != preflight.get("config_sha256"):
            raise ValueError(f"Mesh configuration hash differs: {mesh_task.task_key}")
        by_subject[mesh_task.subject_id] = mesh_task
    if tuple(by_subject) != config.subjects:
        missing = sorted(set(config.subjects) - set(by_subject))
        extra = sorted(set(by_subject) - set(config.subjects))
        raise ValueError(
            f"Mesh subjects differ from configured order; missing={missing}, extra={extra}"
        )

    for target in config.targets:
        resolved = resolve_confirmed_stimulation(
            target.montage_preset, targets_csv=config.input.targets_csv
        )
        expected_roi = {
            "left_hippocampus": "Left_Hippocampus",
            "right_m1": "ctx_rh_G_precentral",
        }[target.name]
        if resolved.target_roi != expected_roi:
            raise ValueError(
                f"Target {target.name} montage resolves to {resolved.target_roi}, "
                f"expected {expected_roi}"
            )

    tasks: list[PropagationTask] = []
    for subject in config.subjects:
        mesh_task = by_subject[subject]
        mesh_hash = _validate_mesh_result(config, mesh_task)
        atlas = Path(config.input.atlas_template.format(subject_id=subject))
        cap = Path(config.input.eeg_cap_template.format(subject_id=subject))
        _safe_source(atlas, f"atlas for {subject}")
        _safe_source(cap, f"EEG cap for {subject}")
        for target in config.targets:
            task_root = (
                config.output.root
                / "tasks"
                / subject
                / target.name
                / config.input.mesh_realization_id
            ).resolve(strict=False)
            tasks.append(
                PropagationTask(
                    task_id=len(tasks),
                    subject_id=subject,
                    realization_id=config.input.mesh_realization_id,
                    target=target.name,
                    montage_preset=target.montage_preset,
                    mesh_path=mesh_task.mesh_path,
                    mesh_sha256=mesh_hash,
                    label_path=mesh_task.label_path,
                    label_sha256=mesh_task.label_sha256,
                    atlas_path=atlas,
                    atlas_sha256=_sha256(atlas),
                    eeg_cap_path=cap,
                    eeg_cap_sha256=_sha256(cap),
                    task_root=task_root,
                    config_sha256=config.sha256,
                    status="ready",
                )
            )
    if len(tasks) != config.execution.expected_simulations:
        raise AssertionError("Propagation task count differs after normalization")
    return tuple(tasks)


def _write_tasks(path: Path, tasks: tuple[PropagationTask, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TASK_FIELDS, delimiter="\t")
        writer.writeheader()
        for task in tasks:
            writer.writerow(
                {
                    key: str(getattr(task, key)) if isinstance(getattr(task, key), Path) else getattr(task, key)
                    for key in TASK_FIELDS
                }
            )
    os.replace(temporary, path)


def read_propagation_tasks(path: str | Path) -> tuple[PropagationTask, ...]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if tuple(reader.fieldnames or ()) != TASK_FIELDS:
            raise ValueError(f"Unexpected propagation task header: {path}")
        rows = list(reader)
    tasks = tuple(
        PropagationTask(
            task_id=int(row["task_id"]),
            subject_id=row["subject_id"],
            realization_id=row["realization_id"],
            target=row["target"],
            montage_preset=row["montage_preset"],
            mesh_path=Path(row["mesh_path"]),
            mesh_sha256=row["mesh_sha256"],
            label_path=Path(row["label_path"]),
            label_sha256=row["label_sha256"],
            atlas_path=Path(row["atlas_path"]),
            atlas_sha256=row["atlas_sha256"],
            eeg_cap_path=Path(row["eeg_cap_path"]),
            eeg_cap_sha256=row["eeg_cap_sha256"],
            task_root=Path(row["task_root"]),
            config_sha256=row["config_sha256"],
            status=row["status"],
        )
        for row in rows
    )
    if any(task.task_id != index for index, task in enumerate(tasks)):
        raise ValueError("Propagation task IDs are not contiguous and ordered")
    return tasks


def preflight_propagation(
    config: PropagationConfig, *, write: bool = True
) -> dict[str, object]:
    tasks = _build_tasks(config)
    summary: dict[str, object] = {
        "schema_version": 1,
        "status": "ready",
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "campaign_id": config.campaign_id,
        "config_path": str(config.source_path),
        "config_sha256": config.sha256,
        "implementation_sha256": implementation_sha256(),
        "mesh_campaign_root": str(config.input.mesh_campaign_root),
        "mesh_task_manifest": str(config.input.mesh_task_manifest),
        "mesh_preflight_summary": str(config.input.mesh_preflight_summary),
        "subjects": list(config.subjects),
        "targets": [target.name for target in config.targets],
        "meshes": len(config.subjects),
        "simulations": len(tasks),
        "component_solves": len(tasks) * 2,
        "expected_metric_rows": len(tasks) * 3,
        "meshing_tasks": 0,
        "segmentation_rerun": False,
        "source_meshes_modified": False,
        "task_manifest": str(config.output.task_manifest),
        "output_root": str(config.output.root),
        "simnibs_version": config.software.expected_version,
        "simnibs_module": config.software.module,
        "interpretation": "paired_uncorrected_vs_corrected_segmentation_mesh_sensitivity",
        "independent_segmentation_repeatability": False,
    }
    if write:
        owner_path = _claim_output(config)
        summary["owner_receipt"] = str(owner_path)
        summary["owner_receipt_sha256"] = _sha256(owner_path)
        _write_tasks(config.output.task_manifest, tasks)
        _atomic_text(
            config.output.preflight_summary,
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
        )
    return summary


def run_propagation_task(
    config: PropagationConfig,
    task_index: int,
    *,
    adapter: object | None = None,
) -> dict[str, object]:
    """Execute one preflight-bound existing-mesh propagation task."""

    preflight = _read_json(config.output.preflight_summary, "propagation preflight")
    if (
        preflight.get("status") != "ready"
        or preflight.get("config_sha256") != config.sha256
        or preflight.get("implementation_sha256") != implementation_sha256()
        or preflight.get("simulations") != config.execution.expected_simulations
    ):
        raise ValueError("Propagation preflight is absent, stale or not ready")
    tasks = read_propagation_tasks(config.output.task_manifest)
    if len(tasks) != config.execution.expected_simulations:
        raise ValueError("Propagation task manifest scope differs from configuration")
    if task_index < 0 or task_index >= len(tasks):
        raise IndexError(
            f"Propagation task index {task_index} outside 0..{len(tasks) - 1}"
        )
    task = tasks[task_index]
    if task.task_id != task_index or task.status != "ready":
        raise ValueError(f"Propagation task {task_index} is not ready")
    if task.config_sha256 != config.sha256:
        raise ValueError("Propagation task configuration hash differs")
    expected_sources = {
        task.label_path: task.label_sha256,
        task.atlas_path: task.atlas_sha256,
        task.eeg_cap_path: task.eeg_cap_sha256,
        config.input.targets_csv: _sha256(config.input.targets_csv),
        config.source_path: config.sha256,
    }
    for source, expected in expected_sources.items():
        _safe_source(source, f"propagation input {source.name}")
        observed = _sha256(source)
        if observed != expected:
            raise ValueError(f"Propagation input SHA-256 differs: {source}")
    _safe_source(task.mesh_path, "propagation head mesh")
    if _sha256(task.mesh_path) != task.mesh_sha256:
        raise ValueError(f"Propagation head mesh SHA-256 differs: {task.mesh_path}")

    stimulation = resolve_confirmed_stimulation(
        task.montage_preset, targets_csv=config.input.targets_csv
    )
    runtime_provenance: dict[str, object]
    if adapter is None:
        import simnibs  # type: ignore

        observed_version = str(getattr(simnibs, "__version__", "unknown"))
        if _normalized_version(observed_version) != _normalized_version(
            config.software.expected_version
        ):
            raise ValueError(
                "Loaded SimNIBS runtime differs from configuration: "
                f"{observed_version} != {config.software.expected_version}"
            )
        runtime_provenance = {
            "reported_version": observed_version,
            "module": config.software.module,
            "configured_python": config.software.python,
            "python_executable": sys.executable,
            "simnibs_path": str(Path(simnibs.__file__).resolve()),
        }

        def forbidden_head_builder(*_args: object, **_kwargs: object) -> Path:
            raise AssertionError("Existing-mesh propagation must not rebuild the head")

        adapter = SimNIBS46RemeshAdapter(
            stimulation=stimulation,
            head_builder=forbidden_head_builder,
            eeg_cap_path=task.eeg_cap_path,
            n_workers=config.execution.cpus_per_task,
            simnibs_version=config.software.expected_version,
            conductivity_overrides_by_name=config.conductivity_by_name,
            conductivity_aliases=config.conductivity_aliases,
            require_all_conductivity_overrides=True,
        )
    else:
        runtime_provenance = {
            "reported_version": getattr(adapter, "version", "unknown"),
            "module": "injected_test_or_external_adapter",
            "configured_python": config.software.python,
            "python_executable": sys.executable,
        }
    input_provenance = {
        "campaign_id": config.campaign_id,
        "config_path": str(config.source_path),
        "config_sha256": config.sha256,
        "implementation_sha256": implementation_sha256(),
        "mesh_campaign_root": str(config.input.mesh_campaign_root),
        "mesh_realization_id": task.realization_id,
        "segmentation_path": str(task.label_path.resolve()),
        "segmentation_sha256": task.label_sha256,
        "atlas_path": str(task.atlas_path.resolve()),
        "atlas_sha256": task.atlas_sha256,
        "eeg_cap_path": str(task.eeg_cap_path.resolve()),
        "eeg_cap_sha256": task.eeg_cap_sha256,
        "targets_csv": str(config.input.targets_csv.resolve()),
        "targets_csv_sha256": stimulation.targets_csv_sha256,
        "stimulation": stimulation.to_dict(),
        "conductivity_by_name": dict(config.conductivity_by_name),
        "conductivity_aliases": {
            key: list(value) for key, value in config.conductivity_aliases.items()
        },
        "runtime": runtime_provenance,
        "interpretation": (
            "paired_uncorrected_vs_corrected_segmentation_mesh_sensitivity"
        ),
        "independent_segmentation_repeatability": False,
    }
    return run_existing_head_task(
        task=ExistingHeadTask(
            subject=task.subject_id,
            target=task.target,
            condition="uncorrected_segmentation_mesh",
            repeat=1,
            repeat_tag=task.realization_id,
        ),
        head_mesh=task.mesh_path,
        expected_mesh_sha256=task.mesh_sha256,
        source_inputs=expected_sources,
        task_root=task.task_root,
        adapter=adapter,  # type: ignore[arg-type]
        expected_version=config.software.expected_version,
        input_provenance=input_provenance,
    )
