"""Study identity, input validation and portable provenance."""

from dataclasses import dataclass
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import nibabel as nib
import numpy as np

from CamCan_Experiment.charm_segmentation_batch.mesh_collected_segmentations import (
    sha256_file,
)
from ti_current_repair.stimulation_config import resolve_confirmed_stimulation

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[1]
ATLAS_SCRIPT = SCRIPTS / "CamCan_Experiment/atlas/make_atlas.sh"
TARGETS = SCRIPTS / "utils/targets.csv"
VERSION = "4.6.0"
MODULE = "SimNIBS/4.6.0-foss-2025b"
POSITIONS = ("original", "straightened")
METHODS = ("intact", "PyDeface", "FSL-Deface", "MRI_Deface", "QuickShear", "AFNI")
PRESETS = {"left_hippocampus": "left-hippocampus", "left_m1": "left-m1"}
LABELS = {"left_hippocampus": 17, "left_m1": 11129}
REPEATS = 10
N = 20
LOCAL_TOOLS = (
    "register",
    "pydeface",
    "fsl",
    "flirt",
    "fsl_deface",
    "fslreorient2std",
    "fslorient",
    "fslswapdim",
    "fslval",
    "fslmaths",
    "fslstats",
    "fslroi",
    "standard_space_roi",
    "convert_xfm",
    "robustfov",
    "imtest",
    "imcp",
    "remove_ext",
    "tmpnam",
    "fslpython",
    "dc",
    "bet",
    "mri_deface",
    "quickshear",
    "afni_refacer2",
    "3dAllineate",
    "3dcalc",
    "3dinfo",
    "tcsh",
    "recon-all",
    "mri_convert",
)
STANAGE_TOOLS = ("charm", "sbatch", "scontrol", "squeue", "sacct")
FSL_RESOURCES = (
    "data/standard/MNI152_T1_1mm_brain.nii.gz",
    "data/standard/MNI152_T1_1mm_BigFoV_facemask.nii.gz",
    "etc/flirtsch/ID_MAT.mat",
    "etc/flirtsch/xyztrans.sch",
    "etc/flirtsch/MNI_to_MNI_BigFoV_facemask.mat",
)
AFNI_RESOURCES = (
    "MNI152_2009_template_SSW.nii.gz",
    "afni_refacer_shell_sym_2.1.nii.gz",
)


def describe():
    count = N * len(POSITIONS) * len(METHODS)
    meshes = count * REPEATS
    simulations = meshes * len(PRESETS)
    return dict(
        participants=N,
        positions=list(POSITIONS),
        conditions=list(METHODS),
        repeats=REPEATS,
        targets=list(PRESETS),
        charm=count,
        temporary_meshes=count,
        meshes=meshes,
        simulations=simulations,
        field_calculations=2 * simulations,
        batches=[count, *([800] * 9), 1],
        automatic_retries=1,
        module=MODULE,
    )


def montages():
    return {
        key: resolve_confirmed_stimulation(preset, targets_csv=TARGETS)
        for key, preset in PRESETS.items()
    }


def validate_ids(subjects):
    if len(subjects) != N or len(set(subjects)) != N:
        raise ValueError(f"Expected {N} unique IXI participants")
    for subject in subjects:
        if not re.fullmatch(r"IXI[0-9]{3}", subject) or subject == "IXI025":
            raise ValueError(f"Invalid or excluded participant {subject}")


@dataclass(frozen=True)
class Task:
    subject: str
    position: str
    method: str
    repeat: int = 0
    target: str = ""

    @property
    def condition(self):
        return f"{self.position}_{self.method}"

    @property
    def repeat_tag(self):
        return f"repeat_{self.repeat:03d}"

    @property
    def head_key(self):
        return Path(self.subject, self.position, self.method)

    @property
    def mesh_key(self):
        return self.head_key / self.repeat_tag

    @property
    def key(self):
        if self.target:
            return self.mesh_key / self.target
        return self.mesh_key if self.repeat else self.head_key


def tasks(subjects):
    validate_ids(subjects)
    heads = [Task(s, p, m) for s in subjects for p in POSITIONS for m in METHODS]
    meshes = [
        Task(t.subject, t.position, t.method, r)
        for t in heads
        for r in range(1, REPEATS + 1)
    ]
    sims = [
        Task(t.subject, t.position, t.method, t.repeat, target)
        for t in meshes
        for target in PRESETS
    ]
    return {"charm": heads, "mesh": meshes, "simulation": sims}


def read_json(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def file_hash(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing, empty or unsafe file {path}")
    return sha256_file(path)


def verify(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Checksum mismatch for {path}")


def hashes(root, files):
    return {str(p.relative_to(root)): file_hash(p) for p in files}


def verify_files(root, files):
    for name, value in files.items():
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"File outside study {path}")
        verify(path, value)


def code_hashes():
    v2 = SCRIPTS / "ti_current_repair/repeatability_v2"
    files = [
        ATLAS_SCRIPT,
        TARGETS,
        SCRIPTS / "ti_current_repair/stimulation_config.py",
        SCRIPTS / "CamCan_Experiment/simulation/target_montages.py",
        SCRIPTS / "CamCan_Experiment/utils/camcan_dataset.py",
        SCRIPTS
        / "CamCan_Experiment/charm_segmentation_batch/mesh_collected_segmentations.py",
        *v2.glob("*.py"),
        *HERE.glob("*.py"),
        *HERE.glob("*.sh"),
        *HERE.glob("*.slurm"),
    ]
    return hashes(SCRIPTS, sorted(files))


@dataclass(frozen=True)
class Study:
    root: Path

    def __post_init__(self):
        root = self.root.resolve()
        if root.is_relative_to(SCRIPTS) or root in SCRIPTS.parents:
            raise ValueError("Choose a separate data directory outside Scripts")
        object.__setattr__(self, "root", root)

    @property
    def config(self):
        settings = read_json(self.root / "study.json")
        required = read_json(HERE / "study.example.json")
        if settings.keys() != required.keys():
            raise ValueError("study.json must have the keys in study.example.json")
        for key in ("atlas_threads", "local_min_gib", "stanage_min_gib"):
            if type(settings[key]) is not int or settings[key] < 1:
                raise ValueError(f"Invalid positive integer for {key}")
        if settings["primary"] not in ("target_p95_v_m", "target_mean_v_m"):
            raise ValueError("Unknown primary result")
        return settings

    def path(self, key):
        return (self.root / self.config[key]).resolve()

    def output(self, stage, task):
        return self.root / "results" / stage / task.key

    @property
    def manifest(self):
        return self.root / "prepared.json"


def cohort(path):
    with path.open(newline="", encoding="utf-8-sig") as src:
        reader = csv.DictReader(src)
        if reader.fieldnames != ["participant", "t1w", "t2w"]:
            raise ValueError("Expected participant,t1w,t2w in cohort.csv")
        rows = list(reader)
    validate_ids([r["participant"] for r in rows])
    pairs = {}
    seen = set()
    for row in rows:
        subject = row["participant"]
        if None in row or not all(row[k] and row[k].strip() for k in ("t1w", "t2w")):
            raise ValueError(f"Expected one T1w and T2w for {subject}")
        pair = tuple((path.parent / row[k]).resolve() for k in ("t1w", "t2w"))
        for image in pair:
            if image in seen:
                raise ValueError(f"duplicate image {image}")
            if not image.name.endswith((".nii", ".nii.gz")):
                raise ValueError(f"Expected NIfTI file {image}")
            seen.add(image)
        pairs[subject] = pair
    return pairs


def check_image(image):
    affine = image.affine
    if len(image.shape) != 3 or min(image.shape) < 2:
        raise ValueError("Expected a 3D image")
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise ValueError("Invalid image affine")
    q, qc = image.get_qform(coded=True)
    s, sc = image.get_sform(coded=True)
    if not (qc or sc) or (qc and sc and not np.allclose(q, s, atol=1e-4, rtol=1e-5)):
        raise ValueError("Missing or conflicting qform and sform")
    if image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError("Expected millimetre geometry")
    axes = affine[:3, :3] / nib.affines.voxel_sizes(affine)
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-4):
        raise ValueError("Sheared image geometry")
    data = np.asarray(image.dataobj)
    if not np.isfinite(data).all() or np.min(data) == np.max(data):
        raise ValueError("Nonfinite or constant image")
    return image


def runtime():
    import simnibs
    from simnibs.mesh_tools.meshing import create_mesh
    from simnibs.simulation import fem
    from simnibs.simulation.sim_struct import TDCSLIST
    from simnibs.utils.TI_utils import get_maxTI

    if simnibs.__version__ != VERSION:
        raise ValueError(f"Require SimNIBS {VERSION}, found {simnibs.__version__}")
    if not all(
        callable(fn) for fn in (create_mesh, fem.tdcs, fem.calc_fields, get_maxTI)
    ):
        raise ValueError("Missing SimNIBS meshing, FEM or TI API")
    settings = Path(simnibs.__file__).parent / "charm.ini"
    cond = {
        str(i): float(c.value)
        for i, c in enumerate(TDCSLIST().cond, 1)
        if c.value is not None and i < 100
    }
    if not all(str(i) in cond for i in (1, 2, 3, 4, 5)):
        raise ValueError("Incomplete SimNIBS conductivity table")
    return {
        "simnibs": VERSION,
        "charm_ini_sha256": file_hash(settings),
        "conductivity": cond,
    }


def python_entry_point(tool):
    with Path(shutil.which(tool)).open("rb") as src:
        shebang = src.readline().decode().strip()
    if not shebang.startswith("#!"):
        raise ValueError(f"Expected Python entry point for {tool}")
    return shebang[2:].split()


def tool_versions():
    fsl = Path(os.environ["FSLDIR"])
    fs = Path(os.environ["FREESURFER_HOME"])
    versions = {
        "FSL": (fsl / "etc/fslversion").read_text().strip(),
        "FreeSurfer": (fs / "build-stamp.txt").read_text().strip(),
    }
    for tool, option in (
        ("register", "--version"),
        ("afni_refacer2", "-help"),
        ("mri_deface", "--version"),
    ):
        result = subprocess.run(
            [tool, option], capture_output=True, text=True, timeout=60
        )
        output = (result.stdout + result.stderr).strip()
        if tool == "afni_refacer2":
            match = re.search(r"\bver\s*=\s*([\d.]+)", output)
            if not match:
                raise ValueError("Could not identify afni_refacer2 version")
            output = match.group(1)
        elif tool == "mri_deface" and (result.returncode or not output):
            # The standalone binary does not always implement --version.
            output = "binary sha256 " + file_hash(Path(shutil.which(tool)).resolve())
        elif result.returncode or not output:
            raise ValueError(f"Version check failed for {tool}")
        versions[tool] = output
    for tool in ("pydeface", "quickshear"):
        versions[tool] = subprocess.check_output(
            [
                *python_entry_point(tool),
                "-c",
                "import importlib, importlib.metadata as m, sys; "
                "importlib.import_module(sys.argv[1]); print(m.version(sys.argv[1]))",
                tool,
            ],
            text=True,
            timeout=60,
        ).strip()
    if versions["register"] != VERSION:
        raise ValueError("register must be from SimNIBS 4.6.0")
    if versions["quickshear"] != "1.2.0":
        raise ValueError("Require QuickShear 1.2.0")
    return versions


def tool_resources():
    """Check the reference files used internally by the defacing programs."""
    fsl = Path(os.environ["FSLDIR"])
    afni = Path(shutil.which("afni_refacer2")).resolve().parent
    paths = [fsl / name for name in FSL_RESOURCES]
    paths.extend(afni / name for name in AFNI_RESOURCES)
    templates = subprocess.check_output(
        [
            *python_entry_point("pydeface"),
            "-c",
            "from pydeface.utils import initial_checks; print(*initial_checks(), sep=chr(10))",
        ],
        text=True,
        timeout=60,
    ).splitlines()
    if len(templates) != 2:
        raise ValueError("Missing PyDeface registration template or face mask")
    paths.extend(Path(name) for name in templates)
    return {str(path): file_hash(path.resolve()) for path in paths}


def check_defacing_space(study, remaining):
    # Allow 1 GiB per outstanding participant plus 4 GiB for working files.
    # Completed subjects already occupy space measured by disk_usage().
    minimum = remaining + 4
    free = shutil.disk_usage(study.root).free / 2**30
    if free < minimum:
        raise ValueError(f"Need {minimum} GiB free for defacing in {study.root}")
    return minimum


def preflight(study, *, stanage=False, deface_only=False):
    if stanage and deface_only:
        raise ValueError("Defacing is a local preparation step")
    tools = STANAGE_TOOLS if stanage else LOCAL_TOOLS
    if deface_only:
        tools = tuple(
            name for name in tools if name not in ("recon-all", "mri_convert")
        )
    errors = [f"Missing executable {tool}" for tool in tools if not shutil.which(tool)]
    report = {
        "scope": describe(),
        "errors": errors,
        "site": "stanage" if stanage else "local",
    }
    if deface_only:
        report["scope"] = {
            "participants": N,
            "positions": list(POSITIONS),
            "methods": list(METHODS[1:]),
            "defaced_pairs": N * len(POSITIONS) * (len(METHODS) - 1),
            "intact_pairs": N * len(POSITIONS),
        }
    try:
        settings = study.config
        report["settings_sha256"] = file_hash(study.root / "study.json")
        report["code"] = code_hashes()
        report["montages"] = {k: v.to_dict() for k, v in montages().items()}
        report["free_gib"] = shutil.disk_usage(study.root).free / 2**30
        minimum = settings["stanage_min_gib" if stanage else "local_min_gib"]
        if not deface_only and report["free_gib"] < minimum:
            errors.append(f"Need {minimum} GiB free in {study.root}")
        if stanage:
            if MODULE not in os.environ.get("LOADEDMODULES", "").split(":"):
                errors.append(f"Load {MODULE}")
            from .preparation import prepared

            if not errors:
                evidence = prepared(study, verify_all=True)
                report["prepared_sha256"] = evidence["sha256"]
                report["review_sha256"] = evidence["review_sha256"]
                report["runtime"] = evidence["runtime"]
                report["executables"] = {
                    key: file_hash(Path(shutil.which(key)).resolve())
                    for key in STANAGE_TOOLS
                }
                if (
                    subprocess.check_output(["charm", "--version"], text=True).strip()
                    != VERSION
                ):
                    errors.append("Incorrect CHARM version")
        else:
            images = cohort(study.path("cohort"))
            files = [
                study.path(k) for k in ("cohort", "brain_gca", "face_gca", "reference")
            ]
            if deface_only:
                pending = sum(
                    not (study.root / "preparation" / s / "complete.json").exists()
                    for s in images
                )
                report["pending_participants"] = pending
                report["minimum_free_gib"] = check_defacing_space(study, pending)
            else:
                files.append(study.path("license"))
            files.extend(p for pair in images.values() for p in pair)
            report["inputs"] = {str(p): file_hash(p) for p in files}
            if (
                len(
                    {report["inputs"][str(p)] for pair in images.values() for p in pair}
                )
                != 2 * N
            ):
                errors.append("Duplicate scan contents")
            for path in (
                study.path("reference"),
                *(p for pair in images.values() for p in pair),
            ):
                try:
                    check_image(nib.load(path))
                except (ValueError, OSError, nib.filebasedimages.ImageFileError) as exc:
                    errors.append(f"{path} - {exc}")
            if not errors:
                report["runtime"] = runtime()
                import matplotlib

                report["versions"] = tool_versions()
                report["versions"]["matplotlib"] = matplotlib.__version__
                report["resources"] = tool_resources()
                report["executables"] = {
                    key: file_hash(Path(shutil.which(key)).resolve()) for key in tools
                }
    except (
        KeyError,
        ValueError,
        RuntimeError,
        TypeError,
        ImportError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        errors.append(str(exc))
    report["ready"] = not errors
    return report
