#!/bin/bash
set -euo pipefail

HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="$(cd "$HPC_DIR/.." && pwd)"
PIPELINE_DIR="${PIPELINE_DIR:-$(cd "$PACKAGE_DIR/.." && pwd)}"
export PYTHONPATH="$PIPELINE_DIR:${PYTHONPATH:-}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
ANALYSIS_PYTHON="${ANALYSIS_PYTHON:-$PYTHON_BIN}"
SBATCH_BIN="${SBATCH_BIN:-sbatch}"
DATASET_ROOT="${SEGDET_DATASET_ROOT:-/mnt/parscratch/users/cop23bi/final_132_repeatability_combined_dataset_v1}"
STAGING_ROOT="${SEGDET_CHARM460_ROOT:-/mnt/parscratch/users/cop23bi/segmentation_determinism_charm460_v1}"
SOURCE_ROOT="/mnt/parscratch/users/cop23bi/ti_dataset_final_132_balanced_10_corrected"
PARTITION="${SEGDET_PARTITION:-sheffield}"
CPUS="${SEGDET_CPUS:-8}"
MEMORY="${SEGDET_MEMORY:-32G}"
TIME_LIMIT="${SEGDET_TIME_LIMIT:-08:00:00}"
MAX_CONCURRENT="${SEGDET_MAX_CONCURRENT:-10}"
MAX_RETRIES="${SEGDET_MAX_RETRIES:-1}"
MODE="${1:-scope}"
export SEGDET_CAMPAIGN="charm460_native_v1"
export SEGDET_OUTPUT_ROOT="$STAGING_ROOT"
export SEGDET_SOURCE_ROOT="$SOURCE_ROOT"
export SEGDET_DATASET_ROOT="$DATASET_ROOT"
export SEGDET_STAGING_ROOT="$STAGING_ROOT"

case "$MODE" in
    scope|preflight|init|run|status|analyze) ;;
    *)
        echo "Usage: $0 {scope|preflight|init|run|status|analyze}" >&2
        exit 2
        ;;
esac

if [[ "$CPUS" != "8" || "$MEMORY" != "32G" || "$TIME_LIMIT" != "08:00:00" ]]; then
    echo "Segmentation resources are pinned to 8 CPU, 32G, 08:00:00." >&2
    exit 2
fi
if [[ "$MAX_CONCURRENT" != "10" ]]; then
    echo "Array concurrency is pinned to 10." >&2
    exit 2
fi
if ! [[ "$MAX_RETRIES" =~ ^[01]$ ]]; then
    echo "SEGDET_MAX_RETRIES must be 0 or 1." >&2
    exit 2
fi
if [[ "${SEGDET_REPEATS_PER_ARM:-10}" != "10" ]]; then
    echo "Segmentation repeat scope is pinned to 10." >&2
    exit 2
fi

required=(
    "$HPC_DIR/module_preflight_460.slurm"
    "$HPC_DIR/charm460_array.slurm"
    "$HPC_DIR/collect_charm460.slurm"
)
for path in "${required[@]}"; do
    if [[ ! -f "$path" ]]; then
        echo "Missing workflow file: $path" >&2
        exit 2
    fi
done

print_scope() {
    printf '%s\n' \
        'Scope:' \
        '  workflow: native SimNIBS 4.6 CHARM segmentation determinism follow-up' \
        "  source dataset: $SOURCE_ROOT" \
        "  staging root: $STAGING_ROOT" \
        "  future combined-dataset extension: $DATASET_ROOT/extensions/segmentation_determinism_charm460_v1" \
        '  subject: sub-CC110174' \
        '  implementation: SimNIBS 4.6.0 CHARM' \
        '  independent repeats: 10' \
        '  scientific segmentation tasks: 10' \
        '  scheduler tasks: 12 (1 module preflight + 10 array elements + 1 collector)' \
        '  surface tasks: 0' \
        '  meshing tasks: 0' \
        '  FEM simulation tasks: 0' \
        '  resources: sheffield; 8 CPU; 32G; 08:00:00; array 0-9%10' \
        '  retries: at most 1 exact array-element requeue' \
        '  submission default: none'
}

case "$MODE" in
    scope)
        print_scope
        exec "$PYTHON_BIN" -m simnibs_segmentation_determinism scope
        ;;
    preflight)
        exec "$PYTHON_BIN" -m simnibs_segmentation_determinism preflight
        ;;
    init)
        exec "$PYTHON_BIN" -m simnibs_segmentation_determinism init
        ;;
    status)
        exec "$PYTHON_BIN" -m simnibs_segmentation_determinism status
        ;;
    analyze)
        exec "$ANALYSIS_PYTHON" -m simnibs_segmentation_determinism analyze
        ;;
esac

print_scope
"$PYTHON_BIN" -m simnibs_segmentation_determinism preflight
"$PYTHON_BIN" -m simnibs_segmentation_determinism init

log_root="$STAGING_ROOT/_pipeline/logs"
workflow_root="$STAGING_ROOT/_pipeline/workflow"
ledger="$STAGING_ROOT/_pipeline/job_ids.tsv"
mkdir -p "$log_root/module_preflight" "$log_root/simnibs460_charm" \
    "$log_root/collector" "$workflow_root"
submission_receipt="$workflow_root/submission.json"
submission_lock="$workflow_root/submission.lock"
if [[ -e "$submission_receipt" || -d "$submission_lock" ]]; then
    echo "A submission receipt or lock already exists; refusing duplicate campaign submission." >&2
    exit 2
fi
if ! mkdir "$submission_lock"; then
    echo "Could not acquire the atomic submission lock: $submission_lock" >&2
    exit 2
fi
if [[ ! -f "$ledger" ]]; then
    printf 'timestamp_utc\tstage\tjob_id\tdependency\n' > "$ledger"
fi

parse_job_id() {
    local raw="$1"
    local job_id="${raw%%;*}"
    if ! [[ "$job_id" =~ ^[0-9]+$ ]]; then
        echo "Could not parse Slurm job ID from: $raw" >&2
        exit 2
    fi
    printf '%s\n' "$job_id"
}

record_job() {
    local stage="$1"
    local job_id="$2"
    local dependency="$3"
    printf '%s\t%s\t%s\t%s\n' \
        "$(date --iso-8601=seconds --utc)" "$stage" "$job_id" "$dependency" >> "$ledger"
}

common_export="ALL,PIPELINE_DIR=$PIPELINE_DIR,SEGDET_CAMPAIGN=$SEGDET_CAMPAIGN,SEGDET_DATASET_ROOT=$DATASET_ROOT,SEGDET_STAGING_ROOT=$STAGING_ROOT,SEGDET_OUTPUT_ROOT=$STAGING_ROOT,SEGDET_SOURCE_ROOT=$SOURCE_ROOT,SEGDET_MAX_RETRIES=$MAX_RETRIES"

raw="$($SBATCH_BIN --parsable --partition="$PARTITION" --open-mode=append \
    --output="$log_root/module_preflight/simnibs460-%j.out" \
    --export="$common_export" "$HPC_DIR/module_preflight_460.slurm")"
preflight460="$(parse_job_id "$raw")"
record_job module-preflight-460 "$preflight460" ""

raw="$($SBATCH_BIN --parsable --partition="$PARTITION" --cpus-per-task="$CPUS" \
    --mem="$MEMORY" --time="$TIME_LIMIT" --array="0-9%$MAX_CONCURRENT" \
    --dependency="afterok:$preflight460" --open-mode=append \
    --output="$log_root/simnibs460_charm/slurm-%A_%a.out" \
    --export="$common_export" "$HPC_DIR/charm460_array.slurm")"
array460="$(parse_job_id "$raw")"
record_job simnibs460-charm-array "$array460" "afterok:$preflight460"

raw="$($SBATCH_BIN --parsable --partition="$PARTITION" --cpus-per-task=4 \
    --mem=16G --time=02:00:00 --dependency="afterany:$array460" \
    --open-mode=append --output="$log_root/collector/collect-%j.out" \
    --export="$common_export,SEGDET_GIT_COMMIT=$(git -C "$PIPELINE_DIR/../.." rev-parse HEAD)" \
    "$HPC_DIR/collect_charm460.slurm")"
collector="$(parse_job_id "$raw")"
record_job collector "$collector" "afterany:$array460"

export SEGDET_SUBMISSION_PREFLIGHT460="$preflight460"
export SEGDET_SUBMISSION_ARRAY460="$array460"
export SEGDET_SUBMISSION_COLLECTOR="$collector"
export SEGDET_SUBMISSION_LEDGER="$ledger"
"$PYTHON_BIN" - <<'PY'
import os
from pathlib import Path
from simnibs_segmentation_determinism.provenance import write_json_atomic, write_sha256_sidecar

output = Path(os.environ["SEGDET_OUTPUT_ROOT"]) / "_pipeline/workflow/submission.json"
payload = {
    "schema_version": 1,
    "status": "submitted",
    "source_outputs_modified": False,
    "jobs": {
        "module_preflight_460": os.environ["SEGDET_SUBMISSION_PREFLIGHT460"],
        "simnibs460_charm_array": os.environ["SEGDET_SUBMISSION_ARRAY460"],
        "collector": os.environ["SEGDET_SUBMISSION_COLLECTOR"],
    },
    "job_ids_tsv": os.environ["SEGDET_SUBMISSION_LEDGER"],
}
write_json_atomic(output, payload)
write_sha256_sidecar(output)
PY
rmdir "$submission_lock"

printf '[INFO] CHARM 4.6 segmentation jobs: preflight=%s array=%s collector=%s\n' \
    "$preflight460" "$array460" "$collector"
