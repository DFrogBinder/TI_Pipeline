"""IXI task graph, native SimNIBS execution and campaign validation."""

import csv
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import subprocess

import nibabel as nib
import numpy as np

from CamCan_Experiment.charm_segmentation_batch.mesh_collected_segmentations import (
    create_mesh_from_label,
    write_json_atomic,
)
from ti_current_repair.repeatability_v2.execution import run_existing_head_task
from ti_current_repair.repeatability_v2.mesh_io import (
    load_native_element_field,
    load_tagged_surface,
)
from ti_current_repair.repeatability_v2.simnibs_adapter import SimNIBS46RemeshAdapter
from ti_current_repair.repeatability_v2.production_controller import (
    read_submission_receipt,
)

from .preparation import prepared, prepared_file, same_grid
from .records import artifact, checked, lock, produce
from .study import (
    TARGETS,
    VERSION,
    check_image,
    describe,
    digest,
    file_hash,
    montages,
    read_json,
    tasks,
    verify,
)

LABEL = "m2m_head/label_prep/tissue_labeling_upsampled.nii.gz"
CAP = "m2m_head/eeg_positions/EEG10-10_UI_Jurak_2007.csv"
SETTINGS = "m2m_head/settings.ini"
TEMPORARY = "m2m_head/head.msh"
NATIVE_FILES = {
    "pair1_geometry.msh",
    "pair2_geometry.msh",
    "pair1_field.msh",
    "pair2_field.msh",
    "TI.msh",
}
REGISTRATIONS = (
    "m2m_head/toMNI/Conform2MNI_nonl.nii.gz",
    "m2m_head/toMNI/MNI2Conform_nonl.nii.gz",
)


@dataclass(frozen=True)
class Wave:
    name: str
    stage: str
    start: int
    count: int

    def global_index(self, index):
        if index is None or not 0 <= index < self.count:
            raise ValueError(f"Invalid index for {self.name} - {index}")
        return self.start + index


def waves():
    scope = describe()
    result = [Wave("charm", "charm", 0, scope["charm"])]
    for stage, count in (
        ("mesh", scope["meshes"]),
        ("simulation", scope["simulations"]),
    ):
        for start in range(0, count, 800):
            result.append(
                Wave(
                    f"{stage}_{start // 800 + 1}", stage, start, min(800, count - start)
                )
            )
    return [*result, Wave("validate", "validate", 0, 1)]


def wave(name):
    for item in waves():
        if item.name == name:
            return item
    raise ValueError(f"Unknown IXI wave {name}")


def head_inputs(study, manifest, task):
    return [
        prepared_file(
            study,
            manifest,
            task.subject,
            str(Path(task.position, task.method, f"{k}.nii.gz")),
        )
        for k in ("t1", "t2")
    ]


def eeg_positions(path):
    from simnibs.utils.csv_reader import eeg_positions as read_positions

    return read_positions(path)


def build_head(study, manifest, task, out):
    t1, t2 = head_inputs(study, manifest, task)
    first, second = [check_image(nib.load(p)) for p in (t1, t2)]
    same_grid(second, first)
    command = ["charm", "head", str(t1), str(t2), "--skipregisterT2"]
    with (out / "charm.log").open("w") as log:
        subprocess.run(
            command, cwd=out, check=True, stdout=log, stderr=subprocess.STDOUT
        )
    for name in (TEMPORARY, CAP, *REGISTRATIONS):
        file_hash(out / name)
    verify(out / SETTINGS, manifest["runtime"]["charm_ini_sha256"])
    aligned = same_grid(nib.load(out / "m2m_head/T2_reg.nii.gz"), first)
    if not np.array_equal(aligned, np.asarray(second.dataobj, dtype=np.float32)):
        raise ValueError("CHARM altered the aligned T2w")
    label = check_image(nib.load(out / LABEL))
    values = np.asarray(label.dataobj)
    if not np.all(values == np.rint(values)) or not {1, 2, 3, 4, 5}.issubset(
        np.unique(values)
    ):
        raise ValueError("Missing or invalid CHARM tissue labels")
    cap = eeg_positions(str(out / "m2m_head"))
    for stim in montages().values():
        for pair in (stim.pair1, stim.pair2):
            for name in (pair.anode, pair.cathode):
                if name not in cap or not np.isfinite(cap[name]).all():
                    raise ValueError(f"Invalid electrode position {name}")
    return {
        "label_sha256": file_hash(out / LABEL),
        "command": command,
        "version": VERSION,
    }


def parent(stage, task):
    if stage == "simulation":
        return "mesh", replace(task, target="")
    if stage == "mesh":
        return "charm", replace(task, repeat=0)
    return None


def identity(study, manifest, stage, task):
    inputs = {
        "study": manifest["sha256"],
        "review": manifest["review_sha256"],
        "stage": stage,
        "task": str(task.key),
    }
    upstream = parent(stage, task)
    if upstream:
        record = checked(study.output(*upstream), verify_outputs=False)
        inputs["parent"] = record["sha256"]
    return inputs


def result(study, manifest, stage, task, *, verify_outputs=True):
    root = study.output(stage, task)
    record = checked(
        root, identity(study, manifest, stage, task), verify_outputs=verify_outputs
    )
    meta = record["metadata"]
    if stage == "charm":
        if meta["label_sha256"] != record["outputs"][LABEL]:
            raise ValueError(f"Wrong CHARM label hash for {task.key}")
    else:
        upstream = checked(study.output(*parent(stage, task)), verify_outputs=False)
        if stage == "mesh":
            if (
                meta["label_sha256"] != upstream["outputs"][LABEL]
                or meta["mesh_sha256"] != record["outputs"]["head.msh"]
            ):
                raise ValueError(f"Wrong source label or mesh for {task.key}")
        else:
            ti = Path(meta["ti"])
            required = {str(ti.parent / name) for name in NATIVE_FILES}
            if ti.name != "TI.msh" or not required.issubset(record["outputs"]):
                raise ValueError(f"Incomplete native simulation for {task.key}")
            if (
                meta["source_mesh_sha256"] != upstream["outputs"]["head.msh"]
                or meta["target"] != task.target
                or meta["ti_sha256"] != record["outputs"][meta["ti"]]
            ):
                raise ValueError(f"Wrong mesh, target or TI field for {task.key}")
            check_conductivities(manifest, meta["conductivity_by_tag"])
            centres = np.asarray(list(meta["electrode_centres_mm"].values()))
            if centres.shape != (4, 3) or not np.isfinite(centres).all():
                raise ValueError(f"Invalid electrode centres for {task.key}")
    return record


def output_file(study, manifest, stage, task, name):
    record = result(study, manifest, stage, task, verify_outputs=False)
    path = artifact(study.output(stage, task), record, name)
    verify(path, record["outputs"][name])
    return path


def build_mesh(study, manifest, task, index, out):
    head = replace(task, repeat=0)
    label = output_file(study, manifest, "charm", head, LABEL)
    settings = output_file(study, manifest, "charm", head, SETTINGS)
    expected = result(study, manifest, "charm", head, verify_outputs=False)["metadata"][
        "label_sha256"
    ]
    # The shared mesher requires a BIDS-style identifier for its staging directory.
    payload = create_mesh_from_label(
        subject=f"sub-{task.subject}",
        label_path=label,
        expected_label_hash=expected,
        mesh_path=out / "head.msh",
        result_path=out / "mesh.json",
        task_index=index,
        settings_path=settings,
        staging_root=out,
        provenance={"ixi_task": str(task.key)},
        expected_simnibs_version=VERSION,
        required_tissue_tags=(1, 2, 3, 4, 5),
        overwrite=False,
        reuse_validated=False,
    )
    if payload["label_sha256_after"] != expected:
        raise ValueError("Tissue map changed during remeshing")
    return {"label_sha256": expected, "mesh_sha256": payload["mesh_sha256"]}


def check_conductivities(manifest, cond):
    expected = manifest["runtime"]["conductivity"]
    if not {"1", "2", "3", "4", "5"}.issubset(cond) or any(
        expected.get(k) != v for k, v in cond.items() if int(k) < 100
    ):
        raise ValueError("Tissue conductivity mismatch")


def electrode_centres(run):
    """Measure the area-weighted centre of each current-injection surface in mm."""
    from simnibs import mesh_io

    centres = {}
    for pair, path in run["component_geometry_paths"].items():
        mesh = mesh_io.read_msh(path)
        names = run["electrode_names"][pair]
        tags = run["electrode_surface_tags"][pair]
        for name, tag in zip(names, tags, strict=True):
            nodes, triangles = load_tagged_surface(
                Path(path), tag, mesh_reader=lambda _: mesh
            )
            vertices = nodes[triangles]
            edges = vertices[:, 1:] - vertices[:, :1]
            weights = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
            if not np.isfinite(weights).all() or weights.sum() <= 0:
                raise ValueError(f"Invalid stimulation surface for {name}")
            centres[name] = np.average(
                vertices.mean(axis=1), weights=weights, axis=0
            ).tolist()
    if len(centres) != 4:
        raise ValueError("Expected four distinct stimulation surfaces")
    return centres


def solve_with_log(out, **kwargs):
    logger = logging.getLogger("simnibs")
    handler = logging.FileHandler(out / "solver.log")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(handler)
    try:
        return run_existing_head_task(**kwargs)
    finally:
        logger.removeHandler(handler)
        handler.close()


def simulate(study, manifest, task, out):
    head = replace(task, repeat=0, target="")
    mesh_task = replace(task, target="")
    mesh = output_file(study, manifest, "mesh", mesh_task, "head.msh")
    mesh_hash = result(study, manifest, "mesh", mesh_task, verify_outputs=False)[
        "metadata"
    ]["mesh_sha256"]
    cap = output_file(study, manifest, "charm", head, CAP)
    label = output_file(study, manifest, "charm", head, LABEL)
    atlas = prepared_file(study, manifest, task.subject, "atlas.nii.gz")
    inverse = prepared_file(
        study, manifest, task.subject, f"{task.position}/to_original.txt"
    )
    stim = montages()[task.target]
    sources = {p: file_hash(p) for p in (label, cap, atlas, inverse, TARGETS)}
    adapter = SimNIBS46RemeshAdapter(
        stimulation=stim,
        head_builder=None,
        eeg_cap_path=cap,
        n_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")),
    )
    run = solve_with_log(
        out,
        task=task,
        head_mesh=mesh,
        expected_mesh_sha256=mesh_hash,
        source_inputs=sources,
        task_root=out / "simulation",
        adapter=adapter,
        expected_version=VERSION,
        input_provenance={
            "prepared_sha256": manifest["sha256"],
            "stimulation": stim.to_dict(),
            "condition": task.condition,
            "mesh_key": str(task.mesh_key),
        },
    )
    if len(run["outputs"]) != 5 or run["source_head_mesh_sha256"] != mesh_hash:
        raise ValueError("Invalid simulation output count or source mesh")
    for item in run["outputs"]:
        verify(Path(item["path"]), item["sha256"])
    cond = run["conductivity_by_tag"]
    check_conductivities(manifest, cond)
    for key, pair in (("1", stim.pair1), ("2", stim.pair2)):
        if run["electrode_names"][key] != [pair.anode, pair.cathode] or run[
            "currents_a"
        ][key] != [pair.current_a, -pair.current_a]:
            raise ValueError("Incorrect montage")
    ti = Path(run["ti_msh_path"])
    field = load_native_element_field(ti, "TImax")
    if (
        field.values.ndim != 1
        or not np.isfinite(field.values).all()
        or np.any(field.values < 0)
        or not np.any(field.tetra_tags == 2)
    ):
        raise ValueError("Invalid native TI field")
    return {
        "target": task.target,
        "source_mesh_sha256": mesh_hash,
        "ti": str(ti.relative_to(out)),
        "ti_sha256": file_hash(ti),
        "geometry_sha256": field.geometry_sha256,
        "conductivity_by_tag": cond,
        "electrode_centres_mm": electrode_centres(run),
    }


def run_task(study, name, index):
    batch = wave(name)
    index = batch.global_index(index)
    if batch.stage == "validate":
        return validate(study)
    manifest = prepared(study)
    stage = batch.stage
    task = tasks(manifest["subjects"])[stage][index]
    root = study.output(stage, task)
    inputs = identity(study, manifest, stage, task)
    if stage == "charm":
        head_inputs(study, manifest, task)
    else:
        result(study, manifest, *parent(stage, task))

    def execute(out):
        if stage == "charm":
            return build_head(study, manifest, task, out)
        if stage == "mesh":
            return build_mesh(study, manifest, task, index, out)
        return simulate(study, manifest, task, out)

    produce(root, inputs, execute)
    return result(study, manifest, stage, task, verify_outputs=False)["metadata"]


def inspect_results(study, manifest, *, verify_outputs, batch=None):
    plan = tasks(manifest["subjects"])
    missing = {}
    invalid = {}
    valid = {}
    for stage, units in plan.items():
        if batch:
            if stage != batch.stage:
                continue
            units = units[batch.start : batch.start + batch.count]
        missing[stage] = []
        for task in units:
            root = study.output(stage, task)
            key = f"{stage}/{task.key}"
            if not (root / "complete.json").exists():
                missing[stage].append(str(task.key))
                continue
            try:
                record = result(
                    study, manifest, stage, task, verify_outputs=verify_outputs
                )
                valid[key] = record["sha256"]
            except (OSError, KeyError, ValueError, TypeError) as exc:
                invalid[key] = str(exc)
    counts = {key: len(value) for key, value in missing.items()}
    return {
        "complete": not any(counts.values()) and not invalid,
        "valid": len(valid),
        "missing_counts": counts,
        "missing": missing,
        "invalid": invalid,
        "results_sha256": digest(valid),
    }


def status(study, *, verify_outputs=True):
    manifest = prepared(study)
    report = inspect_results(study, manifest, verify_outputs=verify_outputs)
    receipt = study.root / "submitted_job_ids.tsv"
    if receipt.exists():
        report["jobs"] = {
            key: row.job_id for key, row in read_submission_receipt(receipt).items()
        }
    validation = study.root / "validated.json"
    report["validation_record"] = False
    if report["complete"] and verify_outputs and validation.exists():
        evidence = read_json(validation)
        report["validation_record"] = (
            evidence.get("complete") is True
            and evidence.get("prepared_sha256") == manifest["sha256"]
            and evidence.get("review_sha256") == manifest["review_sha256"]
            and evidence.get("results_sha256") == report["results_sha256"]
        )
    return report


def validate(study):
    with lock(study.root / ".validation.lock"):
        previous = study.root / "validated.json"
        if previous.exists():
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            previous.rename(study.root / f"validated-{timestamp}.json")
        return validate_results(study)


def write_failures(study, manifest, report):
    """Use the validator's findings without rereading the native output files."""
    rows = []
    for stage, units in tasks(manifest["subjects"]).items():
        missing = set(report["missing"][stage])
        for task in units:
            root = study.output(stage, task)
            identity = [
                task.subject,
                task.position,
                task.method,
                stage,
                task.repeat,
                task.target,
            ]
            error = report["invalid"].get(f"{stage}/{task.key}")
            if error or str(task.key) in missing:
                rows.append([*identity, "", error or "missing"])
            attempts = sorted((root / "attempts").glob("attempt_*"))
            complete = None
            if attempts and not error and str(task.key) not in missing:
                complete = checked(root, verify_outputs=False)["attempt"]
            for attempt in attempts:
                failure = attempt / "failure.json"
                if failure.exists():
                    rows.append([*identity, attempt.name, read_json(failure)["error"]])
                elif not error and int(attempt.name[8:]) != complete:
                    rows.append([*identity, attempt.name, "interrupted"])
    path = study.root / "failures.csv"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "subject",
                "position",
                "method",
                "stage",
                "repeat",
                "target",
                "attempt",
                "error",
            ]
        )
        writer.writerows(rows)
    temporary.replace(path)
    return len(rows)


def validate_results(study):
    manifest = prepared(study, verify_all=True)
    report = inspect_results(study, manifest, verify_outputs=True)
    report["failures"] = write_failures(study, manifest, report)
    scope = describe()
    counts = {key: scope[key] for key in ("charm", "meshes", "simulations")}
    if not report["complete"] or report["valid"] != sum(counts.values()):
        write_json_atomic(study.root / "incomplete.json", report)
        raise ValueError(
            f"Study incomplete - {report['missing_counts']}, {len(report['invalid'])} invalid. See incomplete.json"
        )
    report.update(
        {
            "prepared_sha256": manifest["sha256"],
            "review_sha256": manifest["review_sha256"],
            **counts,
        }
    )
    write_json_atomic(study.root / "validated.json", report)
    return report
