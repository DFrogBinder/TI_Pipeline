"""Local MRI preparation. Registration matrices are fixed-to-moving RAS mm."""

import csv
from itertools import product
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import strftime

import nibabel as nib
import numpy as np
from scipy import ndimage

from CamCan_Experiment.charm_segmentation_batch.mesh_collected_segmentations import (
    write_json_atomic,
)

from .records import artifact, checked, lock, produce
from .study import (
    ATLAS_SCRIPT,
    LABELS,
    METHODS,
    POSITIONS,
    check_defacing_space,
    check_image,
    code_hashes,
    cohort,
    digest,
    file_hash,
    preflight,
    read_json,
    runtime,
    validate_ids,
    verify,
)


# The only preparation change since this revision is the conditional MRI_Deface
# retry and terminal progress. All other code, data and tool hashes must match.
PRE_RETRY_SHA256 = "205919a72ac1361791aee077a5412baee8bbfedff3e5321f7ecc493510c20cd7"


def progress(message):
    print(f"{strftime('%H:%M:%S')} {message}", file=sys.stderr, flush=True)


def rigid(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1])
        or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(matrix[:3, :3]), 1)
    ):
        raise ValueError("Expected a proper rigid transformation")
    return matrix


def corners(image, grid_affine, to_source):
    points = np.array(list(product(*[(-0.5, n - 0.5) for n in image.shape])))
    transform = np.linalg.inv(grid_affine) @ np.linalg.inv(to_source) @ image.affine
    return nib.affines.apply_affine(transform, points)


def cropped(image, grid, to_source):
    points = corners(image, grid[1], to_source)
    return bool(
        np.any(points < -0.50001) or np.any(points > np.array(grid[0]) - 0.49999)
    )


def covering_grid(reference, sources, *, spacing=None):
    """Expand the reference lattice by whole voxels to enclose both source FOVs."""
    ref = nib.as_closest_canonical(reference)
    affine = ref.affine.copy()
    shape = np.array(ref.shape)
    if spacing is not None:
        # Preserve the original axes and head pose while matching the reference resolution.
        native = nib.affines.voxel_sizes(affine)
        shape = np.ceil(shape * native / spacing).astype(int)
        affine = nib.affines.rescale_affine(
            affine, np.asarray(ref.shape), spacing, shape
        )
    points = np.concatenate(
        [corners(img, affine, to_source) for img, to_source in sources]
    )
    low = np.minimum(0, np.floor(points.min(axis=0) + 0.5 + 1e-6)).astype(int)
    high = np.maximum(shape, np.ceil(points.max(axis=0) + 0.5 - 1e-6)).astype(int)
    affine[:3, 3] = nib.affines.apply_affine(affine, low)
    grid = tuple(high - low), affine
    if any(cropped(img, grid, matrix) for img, matrix in sources):
        raise ValueError("Clipped source field of view")
    return grid


def resample(image, grid, to_source, *, order=1):
    transform = np.linalg.inv(image.affine) @ to_source @ grid[1]
    # Avoid losing edge voxels through round-off in a lossless reorientation.
    integral = np.isclose(transform, np.rint(transform), atol=1e-8, rtol=0)
    transform[integral] = np.rint(transform[integral])
    return ndimage.affine_transform(
        np.asarray(image.dataobj, dtype=np.float32),
        transform,
        output_shape=grid[0],
        order=order,
        mode="constant",
        cval=0,
    )


def save(path, data, affine):
    img = nib.Nifti1Image(data, affine)
    img.set_qform(affine, code=1)
    img.set_sform(img.get_qform(), code=1)
    img.header.set_xyzt_units("mm")
    nib.save(img, path)


class ToolFailure(RuntimeError):
    def __init__(self, tool, returncode, cwd):
        super().__init__(f"{tool} failed with {returncode} in {cwd}")
        self.returncode = returncode


def run(cmd, cwd):
    env = dict(os.environ, FSLOUTPUTTYPE="NIFTI_GZ", TMPDIR=str(cwd))
    with (cwd / "commands.log").open("a") as log:
        print(cmd, file=log, flush=True)
        result = subprocess.run(
            cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT
        )
    if result.returncode:
        raise ToolFailure(cmd[0], result.returncode, cwd)


def register(directory, fixed, moving, name):
    out = directory / f"{name}.nii.gz"
    run(
        ["register", "-f", str(fixed), "-m", str(moving), "-o", str(out), "-dof", "6"],
        directory,
    )
    return rigid(np.loadtxt(directory / f"{name}_dof6.dat"))


def same_grid(image, reference):
    if image.shape != reference.shape or not np.allclose(
        image.affine, reference.affine, atol=1e-4
    ):
        raise ValueError("Image geometry changed")
    return np.asarray(image.dataobj, dtype=np.float32)


def afni_face(image, t1):
    """Read the face shell on the voxel lattice used by afni_refacer2."""
    if np.allclose(image.affine, t1.affine, atol=1e-4):
        return same_grid(image, t1), "t1"

    # 3dAllineate uses the input as master but can omit its oblique rotation
    # in the shell header. 3dcalc applies the shell by index to the original.
    aligned = t1.affine.copy()
    aligned[:3, :3] = np.diag(nib.affines.voxel_sizes(t1.affine))
    if (
        image.shape != t1.shape
        or nib.aff2axcodes(t1.affine) != ("R", "A", "S")
        or not np.allclose(image.affine, aligned, atol=1e-4, rtol=0)
    ):
        raise ValueError("Invalid AFNI face grid")
    return np.asarray(image.dataobj, dtype=np.float32), "axis_aligned"


def removal(original, output, keep=None, *, exact=False):
    if original.shape != output.shape or not np.isfinite(output).all():
        raise ValueError("Invalid defaced image")
    if keep is None:
        mask = (original != 0) & (output == 0)
        ambiguous = (original == 0) & ndimage.binary_dilation(mask)
        mask = mask.astype(np.float32)
    else:
        if (
            keep.shape != original.shape
            or not np.isfinite(keep).all()
            or np.any((keep < 0) | (keep > 1))
        ):
            raise ValueError("Invalid retention mask")
        # PyDeface's interpolated keep mask can contain very small fractions.
        # Preserve these in the saved complement and apply the original directly.
        mask = 1 - keep.astype(np.float64)
        ambiguous = np.zeros(original.shape, dtype=bool)
    retention = keep if keep is not None else 1 - mask
    expected = original * retention
    matches = (
        np.array_equal(expected, output)
        if exact
        else np.allclose(expected, output, atol=1e-5, rtol=1e-5)
    )
    if not matches:
        raise ValueError("Removal mask does not reproduce the tool output")
    if not np.any((mask > 0) & (original != 0)) or not np.any(output):
        raise ValueError("Empty removal or empty defaced image")
    return mask, ambiguous


def overlay(path, base, extra, *, mask=False):
    """Three orthogonal views at three locations for registration and mask review."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 10))
    axes = fig.subplots(3, 3)
    vmax = np.percentile(base[base > 0], 99)
    upper = 1 if mask else np.percentile(extra[extra > 0], 99)
    for axis, row in enumerate(axes):
        for fraction, panel in zip((0.3, 0.5, 0.7), row):
            index = int(base.shape[axis] * fraction)
            panel.imshow(
                np.take(base, index, axis).T,
                origin="lower",
                cmap="gray",
                vmin=0,
                vmax=vmax,
            )
            layer = np.take(extra, index, axis).T
            panel.imshow(
                np.ma.masked_where(layer <= 0, layer),
                origin="lower",
                cmap="autumn",
                vmin=0,
                vmax=upper,
                alpha=0.5,
            )
            panel.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def retry_mri_deface(cmd, dest, t1, original, brain):
    # FreeSurfer's GCA reports an atlas white-matter mean of 144. Use the
    # upper quartile of the brain signal as a robust scale for this retry.
    reference = float(np.percentile(original[brain], 75))
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("Invalid brain intensity for MRI_Deface retry")
    # Keep float32 so mri_deface performs its usual internal conformation.
    # A uint8 input skips that step and can misalign the atlas.
    scaled = np.clip(original * (144 / reference), 1, 255)
    scaled[original == 0] = 0
    path = dest / "input_scaled.nii.gz"
    save(path, scaled, t1.affine)
    retry = [cmd[0], "-noiscale", path.name, *cmd[2:]]
    progress("  MRI_Deface retry with scaled T1w intensities")
    run(retry, dest)
    return (
        retry,
        scaled,
        {
            "reason": "GCAhistoScaleImageIntensities: could not find wm peak",
            "initial_command": cmd,
            "brain_p75": reference,
            "target": 144,
        },
    )


def deface(study, method, source, dest):
    dest.mkdir()
    t1 = nib.load(source / "t1.nii.gz")
    t2 = same_grid(nib.load(source / "t2.nii.gz"), t1)
    brain = same_grid(nib.load(source / "brain.nii.gz"), t1) > 0
    original = np.asarray(t1.dataobj, dtype=np.float32)
    raw = dest / "tool.nii.gz"
    keep_path = dest / "keep.nii.gz"
    src = str(source / "t1.nii.gz")
    if method == "PyDeface":
        # --nocleanup writes the warped retention mask beside the input.
        shutil.copyfile(src, dest / "input.nii.gz")
        cmd = ["pydeface", "input.nii.gz", "--outfile", raw.name, "--nocleanup"]
    elif method == "FSL-Deface":
        cmd = ["fsl_deface", src, raw.name, "-d", keep_path.name]
    elif method == "MRI_Deface":
        cmd = [
            "mri_deface",
            src,
            str(study.path("brain_gca")),
            str(study.path("face_gca")),
            raw.name,
        ]
    elif method == "QuickShear":
        cmd = ["quickshear", src, str(source / "brain.nii.gz"), raw.name, "10"]
    elif method == "AFNI":
        cmd = ["afni_refacer2", "-input", src, "-mode_deface", "-prefix", raw.name]
    else:
        raise ValueError(f"Unknown defacer {method}")
    retry = None
    try:
        run(cmd, dest)
    except ToolFailure as exc:
        if (
            method != "MRI_Deface"
            or exc.returncode != 252
            or b"GCAhistoScaleImageIntensities: could not find wm peak"
            not in (dest / "commands.log").read_bytes()
        ):
            raise
        cmd, scaled, retry = retry_mri_deface(cmd, dest, t1, original, brain)
    if method == "PyDeface" and (dest / "input_pydeface_mask.nii.gz").exists():
        (dest / "input_pydeface_mask.nii.gz").rename(keep_path)
    if method == "AFNI" and not raw.exists():
        # afni_refacer2 2.7 appends the mode to the prefix even for a single mode.
        (dest / "tool.deface.nii.gz").rename(raw)
    output = same_grid(nib.load(raw), t1)
    keep = (
        same_grid(nib.load(keep_path), t1)
        if method in ("FSL-Deface", "PyDeface")
        else None
    )
    face_path = dest / "tool.face.nii.gz"
    face_grid = None
    if method == "AFNI" and face_path.exists():
        face, face_grid = afni_face(nib.load(face_path), t1)
        if not np.isfinite(face).all() or not np.any(face):
            raise ValueError("Invalid AFNI face volume")
        # AFNI's -isola can also remove isolated voxels outside the face.
        ambiguous = (face == 0) & (original != 0) & (output == 0)
        keep = ((face == 0) & ~ambiguous).astype(np.float32)
        mask, _ = removal(original, output, keep, exact=True)
    elif retry:
        # Only the mask transfers from the scaled tool output to the study pair.
        mask, ambiguous = removal(scaled, output, exact=True)
        output = original * (1 - mask)
    else:
        mask, ambiguous = removal(original, output, keep)
    if keep is None:
        ambiguous |= (original == 0) & (t2 != 0)
    masked_t2 = t2 * (keep if keep is not None else 1 - mask)
    if not np.any(masked_t2):
        raise ValueError(f"{method} removed all T2w signal")
    save(dest / "t1.nii.gz", output, t1.affine)
    save(dest / "t2.nii.gz", masked_t2, t1.affine)
    save(dest / "removal.nii.gz", mask, t1.affine)
    save(dest / "ambiguous.nii.gz", ambiguous.astype(np.uint8), t1.affine)
    overlay(dest / "removal.png", original, mask, mask=True)
    write_json_atomic(
        dest / "qc.json",
        {
            "command": cmd,
            "method": method,
            "retry": retry,
            "afni_face_grid": face_grid,
            "inferred": keep is None,
            "removed_voxels": int(np.count_nonzero(mask)),
            "ambiguous_voxels": int(ambiguous.sum()),
            "brain_overlap_voxels": int(np.count_nonzero(brain & (mask > 0))),
            "partial_voxels": int(np.count_nonzero((mask > 0) & (mask < 1))),
            "review_required": bool(
                retry or ambiguous.any() or np.any(brain & (mask > 0))
            ),
        },
    )


def make_atlas(study, subject, t1, directory):
    base = directory / "atlas_work"
    anat = base / subject / "anat"
    anat.mkdir(parents=True)
    suffix = ".nii.gz" if t1.name.endswith(".nii.gz") else ".nii"
    shutil.copyfile(t1, anat / f"{subject}_T1w{suffix}")
    cmd = [
        "bash",
        str(ATLAS_SCRIPT),
        str(base),
        str(study.config["atlas_threads"]),
        str(study.path("license")),
        subject,
    ]
    with (directory / "atlas.log").open("w") as log:
        result = subprocess.run(
            cmd,
            cwd=directory,
            env=dict(os.environ, ATLAS_BACKEND="native", RECON_ALL_EXTRA_ARGS="-cw256"),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(f"Atlas failed for {subject}")
    path = base / "FastSurfer_out" / subject / "mri/aparc.a2009s+aseg.nii.gz"
    atlas = check_image(nib.load(path))
    labels = np.asarray(atlas.dataobj)
    if not np.all(labels == np.rint(labels)) or not all(
        np.any(labels == i) for i in LABELS.values()
    ):
        raise ValueError(f"Missing or invalid atlas regions for {subject}")
    shutil.copyfile(path, directory / "atlas.nii.gz")


def prepare_subject(study, subject, pair, directory, *, deface_only=False):
    t1, t2 = (check_image(nib.load(path)) for path in pair)
    reference = check_image(nib.load(study.path("reference")))
    if deface_only:
        progress(f"{subject}  Aligning T2w to T1w")
    t1_to_t2 = register(directory, *pair, "aligned_t2")
    if deface_only:
        progress(f"{subject}  Aligning T1w to the reference")
    straight_to_t1 = register(
        directory, study.path("reference"), pair[0], "aligned_head"
    )
    np.savetxt(directory / "t2_to_t1.txt", np.linalg.inv(t1_to_t2))
    if not deface_only:
        make_atlas(study, subject, pair[0], directory)
    if deface_only:
        progress(f"{subject}  Computing the BET brain mask")
    run(["bet", str(pair[0]), "bet.nii.gz", "-R", "-m"], directory)
    brain = check_image(nib.load(directory / "bet_mask.nii.gz"))
    if not np.isin(same_grid(brain, t1), [0, 1]).all():
        raise ValueError("Expected a binary BET mask")
    for position, fixed, to_t1 in (
        ("original", t1, np.eye(4)),
        ("straightened", reference, straight_to_t1),
    ):
        if deface_only:
            progress(f"{subject}  {position}  Preparing intact images")
        base = directory / position
        source = base / "intact"
        source.mkdir(parents=True)
        to_t2 = t1_to_t2 @ to_t1
        spacing = nib.affines.voxel_sizes(reference.affine) if deface_only else None
        grid = covering_grid(fixed, [(t1, to_t1), (t2, to_t2)], spacing=spacing)
        np.savetxt(base / "to_original.txt", to_t1)
        np.savetxt(base / "from_original.txt", np.linalg.inv(to_t1))
        np.savetxt(base / "to_t2.txt", to_t2)
        a = resample(t1, grid, to_t1)
        b = resample(t2, grid, to_t2)
        mask = resample(brain, grid, to_t1, order=0).astype(np.uint8)
        if not np.any(mask) or not np.any(a[mask > 0]) or not np.any(b[mask > 0]):
            raise ValueError(f"Missing signal in brain mask for {subject} {position}")
        for name, data in [("t1", a), ("t2", b), ("brain", mask)]:
            save(source / f"{name}.nii.gz", data, grid[1])
        overlay(base / "t1_t2.png", a, b)
        overlay(base / "brain.png", a, mask, mask=True)
        if position == "straightened":
            ref = resample(reference, grid, np.eye(4))
            overlay(base / "reference.png", ref, a)
        write_json_atomic(
            base / "geometry.json",
            {
                "shape": grid[0],
                "affine": grid[1].tolist(),
                "axes": nib.aff2axcodes(grid[1]),
                "cropped": False,
            },
        )
        for index, method in enumerate(METHODS[1:], 1):
            if deface_only:
                progress(f"{subject}  {position}  {index}/5  {method}")
            try:
                deface(study, method, source, base / method)
            except Exception as exc:
                raise RuntimeError(
                    f"Defacing failed for {subject}/{position}/{method} - {exc}"
                ) from exc
    return {"subject": subject, "positions": list(POSITIONS), "methods": list(METHODS)}


def prepare(study, *, deface_only=False):
    with lock(study.root / ".prepare.lock"):
        if deface_only:
            progress("Checking input scans, tools and storage")
        report = preflight(study, deface_only=deface_only)
        if not report["ready"]:
            return report
        pairs = cohort(study.path("cohort"))
        stable = {
            k: report[k]
            for k in (
                "settings_sha256",
                "runtime",
                "versions",
                "code",
                "inputs",
                "executables",
                "resources",
            )
        }
        records = {}
        reused = []
        if deface_only:
            stable["mode"] = "deface_only"
            remaining = report["pending_participants"]
            earlier_code = {
                **stable["code"],
                "defacing_experiment/ixi_study/preparation.py": PRE_RETRY_SHA256,
            }
            earlier_study = digest({**stable, "code": earlier_code})
        study_hash = digest(stable)
        for index, (subject, pair) in enumerate(pairs.items(), 1):
            root = study.root / "preparation" / subject
            inputs = {"study": study_hash, "subject": subject}
            for path in pair:
                verify(path, stable["inputs"][str(path)])
            if deface_only:
                label = f"[{index}/{len(pairs)}] {subject}"
                completed = root / "complete.json"
                if completed.exists():
                    progress(f"{label}  Verifying completed files")
                    previous = {"study": earlier_study, "subject": subject}
                    if read_json(completed)["inputs"] == previous:
                        inputs = previous
                        reused.append(subject)
                else:
                    check_defacing_space(study, remaining)
                    remaining -= 1
                    progress(f"{label}  Starting preparation")
            receipt = produce(
                root,
                inputs,
                lambda out: prepare_subject(
                    study, subject, pair, out, deface_only=deface_only
                ),
            )
            records[subject] = receipt["sha256"]
            if deface_only:
                progress(f"{label}  Complete")
        for name, expected in stable["inputs"].items():
            verify(Path(name), expected)
        for name, expected in stable["resources"].items():
            verify(Path(name).resolve(), expected)
        for tool, checksum in stable["executables"].items():
            executable = shutil.which(tool)
            if not executable:
                raise ValueError(f"Missing executable {tool}")
            verify(Path(executable).resolve(), checksum)
        manifest = {**stable, "subjects": list(pairs), "records": records}
        if reused:
            manifest["prior_defacing"] = {
                "subjects": reused,
                "study_sha256": earlier_study,
                "code": earlier_code,
            }
        manifest["sha256"] = digest(manifest)
        if deface_only:
            path = study.root / "defaced.json"
            if path.exists() and read_json(path) != manifest:
                raise ValueError("Defacing differs from the existing study")
            write_json_atomic(path, manifest)
            return {
                "ready": True,
                "defaced": len(records),
                "defaced_pairs": report["scope"]["defaced_pairs"],
                "manifest": str(path),
                "sha256": manifest["sha256"],
            }
        if study.manifest.exists() and read_json(study.manifest) != manifest:
            raise ValueError("Preparation differs from the existing study")
        write_json_atomic(study.manifest, manifest)
        review = study.root / "review.csv"
        if not review.exists():
            with review.open("x", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    ["participant", "preparation_sha256", "decision", "reviewer"]
                )
                for subject, checksum in records.items():
                    writer.writerow([subject, checksum, "", ""])
        return {
            "ready": True,
            "prepared": len(records),
            "review": str(review),
            "sha256": manifest["sha256"],
        }


def prepared(study, *, verify_all=False):
    data = read_json(study.manifest)
    if data.pop("sha256") != digest(data):
        raise ValueError("Invalid prepared.json checksum")
    validate_ids(data["subjects"])
    if set(data["subjects"]) != data["records"].keys():
        raise ValueError("Missing or unexpected preparation records")
    verify(study.root / "study.json", data["settings_sha256"])
    if data["code"] != code_hashes() or data["runtime"] != runtime():
        raise ValueError("Study implementation or SimNIBS settings changed")
    with (study.root / "review.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    validate_ids([row["participant"] for row in rows])
    for row in rows:
        subject = row["participant"]
        if (
            row["preparation_sha256"] != data["records"][subject]
            or row["decision"] != "approved"
            or not row["reviewer"].strip()
        ):
            raise ValueError(f"Visual review pending or stale for {subject}")
        if verify_all:
            preparation(study, data, subject, verify_all=True)
    if verify_all:
        # Local originals may be offline after transfer. Verify available sources too.
        for path, checksum in data["inputs"].items():
            if Path(path).exists():
                verify(Path(path), checksum)
    return {
        **data,
        "sha256": digest(data),
        "review_sha256": file_hash(study.root / "review.csv"),
    }


def preparation(study, manifest, subject, *, verify_all=False):
    root = study.root / "preparation" / subject
    record = checked(root, verify_outputs=verify_all)
    if record["sha256"] != manifest["records"][subject]:
        raise ValueError(f"Changed preparation record for {subject}")
    return root, record


def prepared_file(study, manifest, subject, name):
    root, record = preparation(study, manifest, subject)
    path = artifact(root, record, name)
    verify(path, record["outputs"][name])
    return path
