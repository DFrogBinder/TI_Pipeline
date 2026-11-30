"""Strict, reusable configuration for existing-CHARM-mesh propagation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any, Mapping


SUPPORTED_TARGETS = {"left_hippocampus", "right_m1"}
REQUIRED_CONDUCTIVITIES = {
    "WM",
    "GM",
    "CSF",
    "Skull",
    "Scalp",
    "Eye",
    "Muscle",
    "Saline",
}


@dataclass(frozen=True)
class TargetConfig:
    name: str
    montage_preset: str


@dataclass(frozen=True)
class PropagationInputConfig:
    mesh_campaign_root: Path
    mesh_task_manifest: Path
    mesh_preflight_summary: Path
    mesh_realization_id: str
    atlas_template: str
    eeg_cap_template: str
    historical_collection_root: Path
    targets_csv: Path


@dataclass(frozen=True)
class PropagationOutputConfig:
    root: Path
    task_manifest: Path
    preflight_summary: Path


@dataclass(frozen=True)
class PropagationSoftwareConfig:
    expected_version: str
    module: str
    python: str


@dataclass(frozen=True)
class PropagationExecutionConfig:
    expected_meshes: int
    expected_simulations: int
    partition: str
    cpus_per_task: int
    memory: str
    time_limit: str
    max_concurrent: int


@dataclass(frozen=True)
class PropagationAnalysisConfig:
    historical_version: str
    historical_condition: str
    historical_repeats: int
    metric: str
    bootstrap_draws: int
    bootstrap_seed: int


@dataclass(frozen=True)
class PropagationConfig:
    schema_version: int
    campaign_id: str
    subjects: tuple[str, ...]
    targets: tuple[TargetConfig, ...]
    input: PropagationInputConfig
    output: PropagationOutputConfig
    software: PropagationSoftwareConfig
    conductivity_by_name: dict[str, float]
    conductivity_aliases: dict[str, tuple[str, ...]]
    execution: PropagationExecutionConfig
    analysis: PropagationAnalysisConfig
    source_path: Path
    sha256: str


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _exact(
    value: Mapping[str, Any], required: set[str], label: str
) -> None:
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - required)
    if missing:
        raise ValueError(f"{label} has missing field(s): {', '.join(missing)}")
    if unknown:
        raise ValueError(f"{label} has unknown field(s): {', '.join(unknown)}")


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _integer(value: object, label: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _path(value: object, base: Path, label: str) -> Path:
    path = Path(_text(value, label)).expanduser()
    return (path if path.is_absolute() else base / path).resolve(strict=False)


def _output_path(value: object, root: Path, label: str) -> Path:
    relative = PurePosixPath(_text(value, label))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must be a safe path relative to output.root")
    return (root / Path(*relative.parts)).resolve(strict=False)


def _template(value: object, base: Path, label: str) -> str:
    raw = _text(value, label)
    if "{subject_id}" not in raw:
        raise ValueError(f"{label} must contain {{subject_id}}")
    path = Path(raw).expanduser()
    return str(path if path.is_absolute() else (base / path).resolve(strict=False))


def _overlaps(left: Path, right: Path) -> bool:
    left = left.resolve(strict=False)
    right = right.resolve(strict=False)
    return left == right or left.is_relative_to(right) or right.is_relative_to(left)


def load_propagation_config(path: str | Path) -> PropagationConfig:
    source = Path(path).expanduser().resolve(strict=True)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid propagation JSON: {source}: {error}") from error
    top = _mapping(raw, "configuration")
    _exact(
        top,
        {
            "schema_version",
            "campaign_id",
            "subjects",
            "targets",
            "input",
            "output",
            "software",
            "conductivity_by_name",
            "conductivity_aliases",
            "execution",
            "analysis",
        },
        "configuration",
    )
    if top["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    subjects_raw = top["subjects"]
    if not isinstance(subjects_raw, list) or not subjects_raw:
        raise ValueError("subjects must be a non-empty JSON list")
    subjects = tuple(_text(value, "subjects[]") for value in subjects_raw)
    if len(subjects) != len(set(subjects)):
        raise ValueError("subjects contains duplicates")
    targets_raw = top["targets"]
    if not isinstance(targets_raw, list) or not targets_raw:
        raise ValueError("targets must be a non-empty JSON list")
    targets: list[TargetConfig] = []
    for index, record_raw in enumerate(targets_raw):
        record = _mapping(record_raw, f"targets[{index}]")
        _exact(record, {"name", "montage_preset"}, f"targets[{index}]")
        name = _text(record["name"], f"targets[{index}].name")
        if name not in SUPPORTED_TARGETS:
            raise ValueError(f"Unsupported native-extraction target: {name}")
        targets.append(
            TargetConfig(
                name=name,
                montage_preset=_text(
                    record["montage_preset"], f"targets[{index}].montage_preset"
                ),
            )
        )
    if len({target.name for target in targets}) != len(targets):
        raise ValueError("targets contains duplicate names")

    base = source.parent
    input_raw = _mapping(top["input"], "input")
    _exact(
        input_raw,
        {
            "mesh_campaign_root",
            "mesh_task_manifest",
            "mesh_preflight_summary",
            "mesh_realization_id",
            "atlas_template",
            "eeg_cap_template",
            "historical_collection_root",
            "targets_csv",
        },
        "input",
    )
    inputs = PropagationInputConfig(
        mesh_campaign_root=_path(
            input_raw["mesh_campaign_root"], base, "input.mesh_campaign_root"
        ),
        mesh_task_manifest=_path(
            input_raw["mesh_task_manifest"], base, "input.mesh_task_manifest"
        ),
        mesh_preflight_summary=_path(
            input_raw["mesh_preflight_summary"],
            base,
            "input.mesh_preflight_summary",
        ),
        mesh_realization_id=_text(
            input_raw["mesh_realization_id"], "input.mesh_realization_id"
        ),
        atlas_template=_template(
            input_raw["atlas_template"], base, "input.atlas_template"
        ),
        eeg_cap_template=_template(
            input_raw["eeg_cap_template"], base, "input.eeg_cap_template"
        ),
        historical_collection_root=_path(
            input_raw["historical_collection_root"],
            base,
            "input.historical_collection_root",
        ),
        targets_csv=_path(input_raw["targets_csv"], base, "input.targets_csv"),
    )
    output_raw = _mapping(top["output"], "output")
    _exact(output_raw, {"root", "task_manifest", "preflight_summary"}, "output")
    output_root = _path(output_raw["root"], base, "output.root")
    output = PropagationOutputConfig(
        root=output_root,
        task_manifest=_output_path(
            output_raw["task_manifest"], output_root, "output.task_manifest"
        ),
        preflight_summary=_output_path(
            output_raw["preflight_summary"], output_root, "output.preflight_summary"
        ),
    )
    for source_root in (
        inputs.mesh_campaign_root,
        inputs.historical_collection_root,
    ):
        if _overlaps(output.root, source_root):
            raise ValueError(
                f"output.root overlaps read-only source root: {source_root}"
            )

    software_raw = _mapping(top["software"], "software")
    _exact(software_raw, {"expected_version", "module", "python"}, "software")
    software = PropagationSoftwareConfig(
        expected_version=_text(
            software_raw["expected_version"], "software.expected_version"
        ),
        module=_text(software_raw["module"], "software.module"),
        python=_text(software_raw["python"], "software.python"),
    )
    if not software.expected_version.startswith("4."):
        raise ValueError("existing CHARM propagation requires SimNIBS 4.x")
    if software.expected_version not in software.module:
        raise ValueError("software.module does not identify expected_version")

    conductivity_raw = _mapping(top["conductivity_by_name"], "conductivity_by_name")
    missing_conductivities = REQUIRED_CONDUCTIVITIES - set(conductivity_raw)
    if missing_conductivities:
        raise ValueError(
            "conductivity_by_name is missing required tissue(s): "
            + ", ".join(sorted(missing_conductivities))
        )
    conductivities: dict[str, float] = {}
    for name, raw_value in conductivity_raw.items():
        if isinstance(raw_value, bool):
            raise ValueError(f"conductivity_by_name.{name} must be positive")
        value = float(raw_value)
        if value <= 0:
            raise ValueError(f"conductivity_by_name.{name} must be positive")
        conductivities[name] = value

    aliases_raw = _mapping(top["conductivity_aliases"], "conductivity_aliases")
    missing_aliases = set(conductivities) - set(aliases_raw)
    unknown_aliases = set(aliases_raw) - set(conductivities)
    if missing_aliases or unknown_aliases:
        raise ValueError(
            "conductivity_aliases keys must exactly match conductivity_by_name; "
            f"missing={sorted(missing_aliases)}, unknown={sorted(unknown_aliases)}"
        )
    conductivity_aliases: dict[str, tuple[str, ...]] = {}
    claimed_runtime_names: dict[str, str] = {}
    for configured_name in conductivities:
        raw_aliases = aliases_raw[configured_name]
        if not isinstance(raw_aliases, list) or not raw_aliases:
            raise ValueError(
                f"conductivity_aliases.{configured_name} must be a non-empty list"
            )
        aliases = tuple(
            _text(value, f"conductivity_aliases.{configured_name}[]")
            for value in raw_aliases
        )
        if len({alias.casefold() for alias in aliases}) != len(aliases):
            raise ValueError(
                f"conductivity_aliases.{configured_name} contains duplicates"
            )
        for alias in aliases:
            folded = alias.casefold()
            owner = claimed_runtime_names.get(folded)
            if owner is not None and owner != configured_name:
                raise ValueError(
                    f"conductivity runtime alias {alias!r} is claimed by "
                    f"{owner!r} and {configured_name!r}"
                )
            claimed_runtime_names[folded] = configured_name
        conductivity_aliases[configured_name] = aliases

    execution_raw = _mapping(top["execution"], "execution")
    _exact(
        execution_raw,
        {
            "expected_meshes",
            "expected_simulations",
            "partition",
            "cpus_per_task",
            "memory",
            "time_limit",
            "max_concurrent",
        },
        "execution",
    )
    execution = PropagationExecutionConfig(
        expected_meshes=_integer(
            execution_raw["expected_meshes"], "execution.expected_meshes"
        ),
        expected_simulations=_integer(
            execution_raw["expected_simulations"], "execution.expected_simulations"
        ),
        partition=_text(execution_raw["partition"], "execution.partition"),
        cpus_per_task=_integer(
            execution_raw["cpus_per_task"], "execution.cpus_per_task"
        ),
        memory=_text(execution_raw["memory"], "execution.memory"),
        time_limit=_text(execution_raw["time_limit"], "execution.time_limit"),
        max_concurrent=_integer(
            execution_raw["max_concurrent"], "execution.max_concurrent"
        ),
    )
    if execution.expected_meshes != len(subjects):
        raise ValueError(
            "execution.expected_meshes must equal the configured subject count"
        )
    if execution.expected_simulations != len(subjects) * len(targets):
        raise ValueError(
            "execution.expected_simulations must equal subjects x targets"
        )

    analysis_raw = _mapping(top["analysis"], "analysis")
    _exact(
        analysis_raw,
        {
            "historical_version",
            "historical_condition",
            "historical_repeats",
            "metric",
            "bootstrap_draws",
            "bootstrap_seed",
        },
        "analysis",
    )
    analysis = PropagationAnalysisConfig(
        historical_version=_text(
            analysis_raw["historical_version"], "analysis.historical_version"
        ),
        historical_condition=_text(
            analysis_raw["historical_condition"], "analysis.historical_condition"
        ),
        historical_repeats=_integer(
            analysis_raw["historical_repeats"], "analysis.historical_repeats"
        ),
        metric=_text(analysis_raw["metric"], "analysis.metric"),
        bootstrap_draws=_integer(
            analysis_raw["bootstrap_draws"], "analysis.bootstrap_draws"
        ),
        bootstrap_seed=_integer(
            analysis_raw["bootstrap_seed"], "analysis.bootstrap_seed", minimum=0
        ),
    )
    if analysis.historical_version != "simnibs4":
        raise ValueError("analysis.historical_version must be simnibs4")
    if analysis.historical_condition != "remesh":
        raise ValueError("analysis.historical_condition must be remesh")

    return PropagationConfig(
        schema_version=1,
        campaign_id=_text(top["campaign_id"], "campaign_id"),
        subjects=subjects,
        targets=tuple(targets),
        input=inputs,
        output=output,
        software=software,
        conductivity_by_name=conductivities,
        conductivity_aliases=conductivity_aliases,
        execution=execution,
        analysis=analysis,
        source_path=source,
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
