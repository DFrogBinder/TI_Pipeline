#!/usr/bin/env bash
#SBATCH --partition=sheffield
#SBATCH --open-mode=append
set -euo pipefail
: "${IXI_PROFILE:?}" "${IXI_PIPELINE_DIR:?}" "${IXI_STAGE:?}" "${SLURM_JOB_ID:?}"
[[ ${EXPECTED_SIMNIBS_VERSION:?} == 4.6.0 && ${SIMNIBS_MODULE:?} == SimNIBS/4.6.0-foss-2025b ]]
module purge
module use "${HOME}/modules"
module load "${SIMNIBS_MODULE}"
export PYTHONNOUSERSITE=1
cd "${IXI_PIPELINE_DIR}"
if [[ $IXI_STAGE == validate ]]; then
  index=0
  job=$SLURM_JOB_ID
else
  index=${SLURM_ARRAY_TASK_ID:?}
  job=${SLURM_ARRAY_JOB_ID:?}_${index}
fi
if python -m defacing_experiment.ixi_study worker --data-root "$IXI_PROFILE" --wave "$IXI_STAGE" --index "$index"; then
  exit 0
else
  rc=$?
fi
if (( ${SLURM_RESTART_COUNT:-0} < 1 )); then
  echo "Requesting the single retry for $job" >&2
  scontrol requeue "$job"
  exit 0
fi
echo "Terminal failure for $job" >&2
exit "$rc"
