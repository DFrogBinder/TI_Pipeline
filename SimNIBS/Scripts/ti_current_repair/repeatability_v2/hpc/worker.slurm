#!/usr/bin/env bash
#SBATCH --partition=sheffield
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -uo pipefail

: "${V2_STAGE:?V2_STAGE is required}"
: "${V2_PROFILE:?V2_PROFILE is required}"
: "${SIMNIBS_MODULE:?SIMNIBS_MODULE is required}"
: "${EXPECTED_SIMNIBS_VERSION:?EXPECTED_SIMNIBS_VERSION is required}"
: "${SLURM_ARRAY_JOB_ID:?SLURM_ARRAY_JOB_ID is required}"
: "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
V2_TASK_OFFSET=${V2_TASK_OFFSET:-0}

if ! [[ "${V2_TASK_OFFSET}" =~ ^[0-9]+$ ]]; then
  echo "V2_TASK_OFFSET must be a non-negative integer, received ${V2_TASK_OFFSET}" >&2
  exit 2
fi
V2_TASK_INDEX=$((V2_TASK_OFFSET + SLURM_ARRAY_TASK_ID))

if [[ "${EXPECTED_SIMNIBS_VERSION}" != "4.6.0" ]]; then
  echo "Expected SimNIBS 4.6.0, received ${EXPECTED_SIMNIBS_VERSION}" >&2
  exit 2
fi
if [[ "${SIMNIBS_MODULE}" != "SimNIBS/4.6.0-foss-2025b" ]]; then
  echo "Expected module SimNIBS/4.6.0-foss-2025b, received ${SIMNIBS_MODULE}" >&2
  exit 2
fi

if ! module purge; then
  echo "Unable to purge inherited modules" >&2
  exit 2
fi
if ! module use "${HOME}/modules"; then
  echo "Unable to add the user module path" >&2
  exit 2
fi
if ! module load "${SIMNIBS_MODULE}"; then
  echo "Unable to load ${SIMNIBS_MODULE}" >&2
  exit 2
fi
export PYTHONNOUSERSITE=1
if ! python -c 'import simnibs, sys; sys.exit(0 if str(simnibs.__version__) == "4.6.0" else 2)'; then
  echo "Worker Python does not resolve to SimNIBS 4.6.0" >&2
  exit 2
fi

python -m ti_current_repair.repeatability_v2 run-stage \
  --profile "${V2_PROFILE}" \
  --stage "${V2_STAGE}" \
  --task-index "${V2_TASK_INDEX}"
rc=$?

if [[ ${rc} -ne 0 && ${SLURM_RESTART_COUNT:-0} -lt 1 ]]; then
  requeue_target="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  echo "Task failed with ${rc}; requesting the single automatic retry" >&2
  requeue_output=$(scontrol requeue "${requeue_target}" 2>&1)
  requeue_rc=$?
  if [[ -n "${requeue_output}" ]]; then
    echo "${requeue_output}" >&2
  fi
  if [[ ${requeue_rc} -ne 0 ]]; then
    echo "Failed to requeue Slurm task ${requeue_target}" >&2
    exit "${requeue_rc}"
  fi
  echo "Requeue accepted for Slurm task ${requeue_target}" >&2
  exit 0
fi

if [[ ${rc} -ne 0 ]]; then
  echo "Terminal failure after bounded retry; preserving append-only logs" >&2
fi
exit "${rc}"
