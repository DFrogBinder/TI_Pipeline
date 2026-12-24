"""Native-volume field summaries and participant-paired comparisons."""

from collections import defaultdict
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import stats

from ti_current_repair.repeatability_v2.mesh_io import load_native_element_field
from ti_current_repair.repeatability_v2.precision import write_metric_table
from ti_current_repair.repeatability_v2.roi import volume_weighted_metrics

from .execution import CAP, LABEL, eeg_positions, output_file, result, validate
from .preparation import prepared, prepared_file, resample, rigid
from .records import produce
from .study import (
    LABELS,
    METHODS,
    POSITIONS,
    PRESETS,
    REPEATS,
    Task,
    montages,
    read_json,
    tasks,
)

ENDPOINTS = (
    "target_p95_v_m",
    "target_mean_v_m",
    "target_above_0_2_mm3",
    "brain_above_0_2_mm3",
    "top5_in_target_mm3",
    "top5_target_fraction",
    "top5_brain_fraction",
)


def strongest(values, volumes):
    """Allocate exactly 5% of brain volume, splitting boundary ties proportionally."""
    order = np.argsort(-values)
    total = volumes.sum() * 0.05
    cutoff = values[order[np.searchsorted(np.cumsum(volumes[order]), total)]]
    high = values > cutoff
    tied = values == cutoff
    selected = volumes * high
    selected[tied] = volumes[tied] * (total - selected.sum()) / volumes[tied].sum()
    return selected


def metrics(field, atlas, to_original, target):
    if isinstance(atlas, Path):
        atlas = nib.load(atlas)
    labels = np.asarray(atlas.dataobj)
    brain = np.isin(field.tetra_tags, (1, 2, 3))
    values = field.values[brain]
    volumes = field.tetra_volumes[brain]
    centres = field.tetra_centres[brain]
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid native brain field")
    voxel = nib.affines.apply_affine(
        np.linalg.inv(atlas.affine) @ rigid(to_original), centres
    )
    indices = np.rint(voxel).astype(np.int64)
    valid = np.all((indices >= 0) & (indices < labels.shape), axis=1)
    target_mask = np.zeros(len(centres), dtype=bool)
    target_mask[valid] = labels[tuple(indices[valid].T)] == LABELS[target]
    target_mask &= field.tetra_tags[brain] == 2
    roi = volume_weighted_metrics(values=values, volumes=volumes, roi_mask=target_mask)
    top = strongest(values, volumes)
    overlap = top[target_mask].sum()
    target_volume = roi["achieved_roi_volume_mm3"]
    above = values > 0.2
    return {
        "target_p95_v_m": roi["p95"],
        "target_mean_v_m": roi["mean"],
        "target_volume_mm3": target_volume,
        "brain_volume_mm3": volumes.sum(),
        "target_above_0_2_mm3": volumes[above & target_mask].sum(),
        "brain_above_0_2_mm3": volumes[above].sum(),
        "top5_in_target_mm3": overlap,
        "top5_target_fraction": overlap / target_volume,
        "top5_brain_fraction": overlap / top.sum(),
    }


def summarize(values):
    mean = float(np.mean(values))
    n = len(values)
    se = float(stats.sem(values))
    half = stats.t.ppf(0.975, n - 1) * se
    if se == 0:
        p = 1.0 if mean == 0 else 0.0
    else:
        p = 2 * stats.t.sf(abs(mean / se), n - 1)
    return dict(n=n, mean_change=mean, ci_low=mean - half, ci_high=mean + half, p=p)


def holm(rows):
    previous = 0.0
    for i, row in enumerate(sorted(rows, key=lambda x: x["p"])):
        previous = min(1.0, max(previous, row["p"] * (len(rows) - i)))
        row["p_holm"] = previous


def compare(rows, subjects, endpoints=ENDPOINTS):
    """Reduce technical repeats first, then form matched differences within each subject."""
    grouped = defaultdict(dict)
    for row in rows:
        key = (row["subject"], row["position"], row["method"], row["target"])
        if row["repeat"] in grouped[key]:
            raise ValueError(f"Duplicate repeat {key}")
        grouped[key][row["repeat"]] = row
    expected = {
        (t.subject, t.position, t.method, target)
        for t in tasks(subjects)["charm"]
        for target in PRESETS
    }
    if set(grouped) != expected:
        raise ValueError("Missing or unexpected participant conditions")
    means = {}
    for key, repeats in grouped.items():
        if set(repeats) != set(range(1, REPEATS + 1)):
            raise ValueError(f"Incomplete repeats for {key}")
        values = {
            e: float(np.mean([r[e] for r in repeats.values()])) for e in endpoints
        }
        if not np.isfinite(list(values.values())).all():
            raise ValueError(f"Invalid condition means {key}")
        means[key] = dict(
            zip(("subject", "position", "method", "target"), key), **values
        )
    changes, summary = [], []
    for target in PRESETS:
        for method in METHODS[1:]:
            by_contrast = defaultdict(list)
            for s in subjects:
                effects = {}
                for position in POSITIONS:
                    active = means[s, position, method, target]
                    intact = means[s, position, "intact", target]
                    effects[position] = {e: active[e] - intact[e] for e in endpoints}
                effects["straightened_minus_original"] = {
                    e: effects["straightened"][e] - effects["original"][e]
                    for e in endpoints
                }
                for contrast, values in effects.items():
                    row = dict(
                        subject=s,
                        target=target,
                        method=method,
                        contrast=contrast,
                        **values,
                    )
                    changes.append(row)
                    by_contrast[contrast].append(row)
            for contrast, group in by_contrast.items():
                for endpoint in endpoints:
                    summary.append(
                        dict(
                            target=target,
                            method=method,
                            contrast=contrast,
                            endpoint=endpoint,
                            **summarize([row[endpoint] for row in group]),
                        )
                    )
    for endpoint in endpoints:
        holm([row for row in summary if row["endpoint"] == endpoint])
    return list(means.values()), changes, summary


def in_original(image, grid, to_original):
    return resample(image, grid, np.linalg.inv(rigid(to_original)), order=0)


def dice(a, b):
    total = a.sum() + b.sum()
    return float(2 * np.count_nonzero(a & b) / total) if total else None


def position_qc(study, manifest, subject, transforms):
    reference = nib.load(
        prepared_file(study, manifest, subject, "original/intact/t1.nii.gz")
    )
    grid = reference.shape, reference.affine
    voxel_mm3 = abs(np.linalg.det(reference.affine[:3, :3]))
    scalp, tissues, masks = [], [], []
    intact_labels, intact_cap, original_masks, original_cap = {}, {}, {}, {}
    names = sorted(
        {
            name
            for stim in montages().values()
            for pair in (stim.pair1, stim.pair2)
            for name in (pair.anode, pair.cathode)
        }
    )
    for position in POSITIONS:
        transform = transforms[position]
        for method in METHODS:
            head = Task(subject, position, method)
            cap = eeg_positions(
                str(output_file(study, manifest, "charm", head, CAP).parents[1])
            )
            coords = {
                name: nib.affines.apply_affine(transform, cap[name]) for name in names
            }
            if position == "original":
                original_cap[method] = coords
            label = nib.load(output_file(study, manifest, "charm", head, LABEL))
            mapped = in_original(label, grid, transform).astype(np.int16)
            if method == "intact":
                intact_labels[position] = mapped
                intact_cap[position] = coords
            baseline = intact_labels[position]
            for tag in sorted(set(np.unique(baseline)) | set(np.unique(mapped))):
                if tag == 0:
                    continue
                a, b = mapped == tag, baseline == tag
                tissues.append(
                    dict(
                        subject=subject,
                        position=position,
                        method=method,
                        tag=int(tag),
                        volume_mm3=a.sum() * voxel_mm3,
                        change_mm3=(a.sum() - b.sum()) * voxel_mm3,
                        dice_vs_intact=dice(a, b),
                        gained_mm3=np.count_nonzero(a & ~b) * voxel_mm3,
                        lost_mm3=np.count_nonzero(~a & b) * voxel_mm3,
                    )
                )
            for name, point in coords.items():
                delta = point - intact_cap[position][name]
                scalp.append(
                    dict(
                        subject=subject,
                        position=position,
                        method=method,
                        electrode=name,
                        x_mm=point[0],
                        y_mm=point[1],
                        z_mm=point[2],
                        dx_mm=delta[0],
                        dy_mm=delta[1],
                        dz_mm=delta[2],
                        displacement_mm=np.linalg.norm(delta),
                        displacement_vs_original_mm=np.linalg.norm(
                            point - original_cap[method][name]
                        ),
                    )
                )
            if method == "intact":
                continue
            path = prepared_file(
                study, manifest, subject, f"{position}/{method}/removal.nii.gz"
            )
            mask = in_original(nib.load(path), grid, transform) > 0
            if position == "original":
                original_masks[method] = mask
            masks.append(
                dict(
                    subject=subject,
                    position=position,
                    method=method,
                    removed_mm3=mask.sum() * voxel_mm3,
                    dice_vs_original=dice(mask, original_masks[method]),
                )
            )
    return scalp, tissues, masks


def field_rows(study, manifest, subject, transforms):
    atlas_path = prepared_file(study, manifest, subject, "atlas.nii.gz")
    atlas = nib.load(atlas_path)
    atlas = nib.Nifti1Image(np.asarray(atlas.dataobj), atlas.affine)
    for position in POSITIONS:
        for method in METHODS:
            for repeat in range(1, REPEATS + 1):
                for target in PRESETS:
                    task = Task(subject, position, method, repeat, target)
                    meta = result(
                        study, manifest, "simulation", task, verify_outputs=False
                    )["metadata"]
                    path = output_file(study, manifest, "simulation", task, meta["ti"])
                    field = load_native_element_field(path, "TImax")
                    if field.geometry_sha256 != meta["geometry_sha256"]:
                        raise ValueError(f"Changed native field geometry {task.key}")
                    yield dict(
                        subject=subject,
                        position=position,
                        method=method,
                        repeat=repeat,
                        target=target,
                        source_msh_path=str(path),
                        ti_sha256=meta["ti_sha256"],
                        source_mesh_sha256=meta["source_mesh_sha256"],
                        stored_field_dtype=field.stored_dtype,
                        analysis_dtype="float64",
                        **metrics(field, atlas, transforms[position], target),
                    )


def failures(study, manifest):
    rows = []
    for stage, units in tasks(manifest["subjects"]).items():
        for t in units:
            root = study.output(stage, t)
            completed = None
            if not (root / "complete.json").exists():
                rows.append(
                    [
                        t.subject,
                        t.position,
                        t.method,
                        stage,
                        t.repeat,
                        t.target,
                        "",
                        "missing",
                    ]
                )
            else:
                try:
                    completed = result(study, manifest, stage, t, verify_outputs=False)[
                        "attempt"
                    ]
                except (KeyError, ValueError, OSError, TypeError) as exc:
                    rows.append(
                        [
                            t.subject,
                            t.position,
                            t.method,
                            stage,
                            t.repeat,
                            t.target,
                            "",
                            str(exc),
                        ]
                    )
            for attempt in sorted((root / "attempts").glob("attempt_*")):
                if (attempt / "failure.json").exists():
                    error = read_json(attempt / "failure.json")["error"]
                elif completed != int(attempt.name[8:]):
                    error = "interrupted"
                else:
                    continue
                rows.append(
                    [
                        t.subject,
                        t.position,
                        t.method,
                        stage,
                        t.repeat,
                        t.target,
                        attempt.name,
                        error,
                    ]
                )
    with (study.root / "failures.csv").open("w", newline="") as stream:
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
    return len(rows)


def analyse(study):
    manifest = prepared(study)
    try:
        validated = validate(study)
    finally:
        count = failures(study, manifest)
    root = study.root / "analysis"

    def compute(directory):
        fields, scalp, tissues, masks = [], [], [], []
        for subject in manifest["subjects"]:
            transforms = {
                p: rigid(
                    np.loadtxt(
                        prepared_file(study, manifest, subject, f"{p}/to_original.txt")
                    )
                )
                for p in POSITIONS
            }
            fields.extend(field_rows(study, manifest, subject, transforms))
            e, t, m = position_qc(study, manifest, subject, transforms)
            scalp.extend(e)
            tissues.extend(t)
            masks.extend(m)
        means, changes, summary = compare(fields, manifest["subjects"])
        for row in summary:
            row["primary"] = row["endpoint"] == study.config["primary"]
        for name, rows in (
            ("fields", fields),
            ("condition_means", means),
            ("individual_changes", changes),
            ("group_comparisons", summary),
            ("electrodes", scalp),
            ("tissues", tissues),
            ("mask_overlap", masks),
        ):
            write_metric_table(directory / f"{name}.csv", rows)
        return {
            "simulations": len(fields),
            "conditions": len(means),
            "comparisons": len(summary),
        }

    record = produce(root, validated, compute)
    return {
        **record["metadata"],
        "failures": count,
        "results": str(root / "attempts" / f"attempt_{record['attempt']:03d}"),
    }
