#!/usr/bin/env bash
#SBATCH --partition=sheffield
#SBATCH --open-mode=append
set -euo pipefail
: "${IXI_PROFILE:?}" "${IXI_PIPELINE_DIR:?}" "${IXI_COMPLETED_WAVE:?}" "${SLURM_JOB_ID:?}"
[[ ${EXPECTED_SIMNIBS_VERSION:?} == 4.6.0 && ${SIMNIBS_MODULE:?} == SimNIBS/4.6.0-foss-2025b ]]
module purge
module use "${HOME}/modules"
module load "${SIMNIBS_MODULE}"
export PYTHONNOUSERSITE=1
cd "${IXI_PIPELINE_DIR}"
exec python -m defacing_experiment.ixi_study controller --data-root "$IXI_PROFILE" --wave "$IXI_COMPLETED_WAVE"
