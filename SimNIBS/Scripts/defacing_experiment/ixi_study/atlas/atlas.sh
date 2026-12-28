#!/usr/bin/env bash
# IXI atlas-only handoff. Run from the extracted input bundle on Stanage.
set -euo pipefail

case "${1:-}" in
    preflight|submit) ;;
    *) echo "Usage: bash atlas.sh {preflight|submit}" >&2; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")"
root="$(pwd -P)"
sha256sum --quiet -c SHA256SUMS

# The shared submitter accepts a scaffold root and a subject list.
export STUDY_ROOT="$root" CAMPAIGN_ROOT="$root"
export STUDY_CONFIG="$root/atlas.json" COHORT_CONFIG="$root/atlas.json"
export SUBJECTS_FILE="$root/subjects.txt" SCAFFOLD_ROOT="$root"
export ATLAS_CAMPAIGN_ROOT="$root/atlas_repair"
export ATLAS_WORK_ROOT="$root/work" FLAT_ATLAS_ROOT="$root/atlases"
export ARRAY_SLURM="$root/cohort_atlas_repair.slurm"
export COLLECT_SLURM="$root/cohort_atlas_collect.slurm"
export FS_LICENSE_FILE="${FS_LICENSE_FILE:-/users/cop23bi/freesurfer_licence.txt}"
export FREESURFER_MODULE=FreeSurfer/7.4.1-centos7_x86_64
export PARTITION=sheffield CPUS_PER_TASK=16 MEMORY=64G TIME_LIMIT=08:00:00
export MAX_CONCURRENT_TASKS=10 ATLAS_WORKERS_PER_ARRAY_TASK=2 TI_COHORT_ATLAS_MAX_RETRIES=2
export COLLECTOR_CPUS=1 COLLECTOR_MEMORY=2G COLLECTOR_TIME=01:00:00
unset ATLAS_SOURCE_ROOTS

exec 9>"$root/.atlas.lock"
flock -n 9
if [[ -e "$ATLAS_CAMPAIGN_ROOT/submitted_job_ids.txt" || -e "$ATLAS_CAMPAIGN_ROOT/submission.intent" ]]; then
    echo "Existing atlas submission. Check the job IDs and validation report." >&2
    exit 1
fi
# Keep the generic report's counts but replace its CamCan label and invocation.
run_atlas() {
    bash "$root/submit_cohort_atlas_repair.sh" ixi20 "$@" |
        sed -e 's/final CamCan cohort subject-space Destrieux atlas repair/IXI20 intact T1w Destrieux atlases/' \
            -e '/^\[INFO\] Submit with:/d'
}
run_atlas --preflight
# The generic preflight searches historical atlas directories. Require fresh IXI inputs.
python3 - "$ATLAS_CAMPAIGN_ROOT/atlas_tasks.tsv" <<'PY'
import csv, sys
from pathlib import Path

with open(sys.argv[1]) as stream:
    rows = list(csv.DictReader(stream, delimiter="\t"))
subjects = Path("subjects.txt").read_text().splitlines()
if len(rows) != 20 or [row["subject"] for row in rows] != subjects:
    raise SystemExit("Expected 20 IXI reconstruction tasks in cohort order")
for index, row in enumerate(rows):
    subject = row["subject"]
    expected = Path.cwd() / "subjects" / subject / "anat" / f"{subject}_T1w.nii.gz"
    if (row["task_id"] != str(index) or row["mode"] != "reconstruct"
            or row["t1_path"] != str(expected) or row["source_atlas"] != "-"):
        raise SystemExit(f"Unexpected atlas source for {subject}")
    if Path(row["freesurfer_subject_dir"]).exists():
        raise SystemExit(f"Existing FreeSurfer state for {subject}")
print("IXI20 verified: 20 intact T1w scans, 10 array elements, 20 Destrieux atlases.")
PY
if [[ $1 == submit ]]; then
    # Keep evidence even if the scheduler accepts the array but the collector fails.
    date -u > "$ATLAS_CAMPAIGN_ROOT/submission.intent"
    run_atlas
fi
