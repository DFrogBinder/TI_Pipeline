"""Package the 20 intact IXI T1w inputs for the existing packed atlas launcher."""

import argparse
import csv
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from ..study import HERE, N, SCRIPTS, cohort, file_hash, verify


def bundle(source, destination):
    source = source.resolve()
    pairs = cohort(source / "cohort.csv")
    with (source / "scan_manifest.csv").open(newline="") as stream:
        checksums = {
            row["participant"]: row
            for row in csv.DictReader(stream)
            if row["contrast"] == "T1w"
        }
    if checksums.keys() != pairs.keys():
        raise ValueError("The scan manifest must cover the exact IXI cohort")
    pipeline = SCRIPTS / "CamCan_Experiment/cohort_pipeline"
    files = {
        "atlas.sh": HERE / "atlas/atlas.sh",
        "submit_cohort_atlas_repair.sh": pipeline / "submit_cohort_atlas_repair.sh",
        "cohort_atlas_repair.slurm": pipeline / "cohort_atlas_repair.slurm",
        "cohort_atlas_collect.slurm": pipeline / "cohort_atlas_collect.slurm",
    }
    subjects = []
    for participant, (t1, _) in pairs.items():
        row = checksums[participant]
        if t1 != source / row["file"] or not t1.name.startswith(participant + "-"):
            raise ValueError(f"T1w identity mismatch for {participant}")
        verify(t1, row["sha256"])
        subject = f"sub-{participant}"
        subjects.append(subject)
        files[f"subjects/{subject}/anat/{subject}_T1w.nii.gz"] = t1
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        files["subjects.txt"] = root / "subjects.txt"
        files["subjects.txt"].write_text("\n".join(subjects) + "\n")
        files["atlas.json"] = root / "atlas.json"
        files["atlas.json"].write_text(json.dumps({"expected_subjects": N}) + "\n")
        sums = root / "SHA256SUMS"
        sums.write_text(
            "".join(f"{file_hash(path)}  {name}\n" for name, path in files.items())
        )
        with tarfile.open(destination, "x") as archive:
            for name, path in files.items():
                archive.add(path, arcname=name)
            archive.add(sums, arcname=sums.name)
    digest = file_hash(destination)
    with destination.with_suffix(".tar.sha256").open("x") as output:
        output.write(f"{digest}  {destination.name}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    bundle(args.source, args.destination)
