#!/usr/bin/env bash
#SBATCH --partition=sheffield
#SBATCH --open-mode=append

set -uo pipefail

: "${V3_FIXED_STAGE:?V3_FIXED_STAGE is required}"
: "${V3_FIXED_PROFILE:?V3_FIXED_PROFILE is required}"
: "${V3_FIXED_PIPELINE_DIR:?V3_FIXED_PIPELINE_DIR is required}"
: "${SIMNIBS_MODULE:?SIMNIBS_MODULE is required}"
: "${EXPECTED_SIMNIBS_VERSION:?EXPECTED_SIMNIBS_VERSION is required}"
: "${SLURM_ARRAY_JOB_ID:?SLURM_ARRAY_JOB_ID is required}"
: "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"

if [[ "${SIMNIBS_MODULE}" != "SimNIBS/3.2.6-foss-2023a" || "${EXPECTED_SIMNIBS_VERSION}" != "3.2.6" ]]; then
  echo "Worker requires SimNIBS/3.2.6-foss-2023a and version 3.2.6" >&2
  exit 2
fi
if ! module purge || ! module use "${HOME}/modules" || ! module load "${SIMNIBS_MODULE}"; then
  echo "Unable to establish the exact SimNIBS 3.2.6 module stack" >&2
  exit 2
fi
export PIPELINE_DIR="${V3_FIXED_PIPELINE_DIR}"
# shellcheck source=/dev/null
source "${V3_FIXED_PIPELINE_DIR}/simnibs_326_repeatability/hpc/activate_compat.sh"
export PYTHONNOUSERSITE=1
if ! python -c 'import simnibs, sys; sys.exit(0 if str(simnibs.__version__) == "3.2.6" else 2)'; then
  echo "Worker Python does not resolve to SimNIBS 3.2.6" >&2
  exit 2
fi

cd "${V3_FIXED_PIPELINE_DIR}"
recovery_args=()
if [[ "${V3_FIXED_ALLOW_INVALID_RECOVERY:-0}" == "1" ]]; then
  recovery_args+=(--allow-invalid-recovery)
elif [[ "${V3_FIXED_ALLOW_INVALID_RECOVERY:-0}" != "0" ]]; then
  echo "V3_FIXED_ALLOW_INVALID_RECOVERY must be 0 or 1" >&2
  exit 2
fi
python -m ti_current_repair.repeatability_v2 v3-fixed run-stage \
  --profile "${V3_FIXED_PROFILE}" \
  --stage "${V3_FIXED_STAGE}" \
  --task-index "${SLURM_ARRAY_TASK_ID}" \
  "${recovery_args[@]}"
rc=$?

if [[ ${rc} -ne 0 && ${SLURM_RESTART_COUNT:-0} -lt 1 ]]; then
  requeue_target="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  echo "Task failed with ${rc}; requesting the single exact-element retry" >&2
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
