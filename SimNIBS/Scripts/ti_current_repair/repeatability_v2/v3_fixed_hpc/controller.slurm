#!/usr/bin/env bash
#SBATCH --partition=sheffield
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --open-mode=append

set -euo pipefail

: "${V3_FIXED_PROFILE:?V3_FIXED_PROFILE is required}"
: "${V3_FIXED_SUBMISSION_RECEIPT:?V3_FIXED_SUBMISSION_RECEIPT is required}"
: "${V3_FIXED_COMPLETED_WAVE:?V3_FIXED_COMPLETED_WAVE is required}"
: "${V3_FIXED_LOG_ROOT:?V3_FIXED_LOG_ROOT is required}"
: "${V3_FIXED_PIPELINE_DIR:?V3_FIXED_PIPELINE_DIR is required}"
: "${V3_FIXED_WORKER_SCRIPT:?V3_FIXED_WORKER_SCRIPT is required}"
: "${V3_FIXED_CONTROLLER_SCRIPT:?V3_FIXED_CONTROLLER_SCRIPT is required}"
: "${SIMNIBS_MODULE:?SIMNIBS_MODULE is required}"
: "${EXPECTED_SIMNIBS_VERSION:?EXPECTED_SIMNIBS_VERSION is required}"
PYTHON_BIN=${PYTHON_BIN:-python}

if [[ "${SIMNIBS_MODULE}" != "SimNIBS/3.2.6-foss-2023a" || "${EXPECTED_SIMNIBS_VERSION}" != "3.2.6" ]]; then
  echo "Controller requires SimNIBS/3.2.6-foss-2023a and version 3.2.6" >&2
  exit 2
fi
module purge
module use "${HOME}/modules"
module load "${SIMNIBS_MODULE}"
export PIPELINE_DIR="${V3_FIXED_PIPELINE_DIR}"
# shellcheck source=/dev/null
source "${V3_FIXED_PIPELINE_DIR}/simnibs_326_repeatability/hpc/activate_compat.sh"
export PYTHONNOUSERSITE=1
if ! "${PYTHON_BIN}" -c 'import simnibs, sys; sys.exit(0 if str(simnibs.__version__) == "3.2.6" else 2)'; then
  echo "Controller Python does not resolve to SimNIBS 3.2.6" >&2
  exit 2
fi
if [[ ! -d "${V3_FIXED_PIPELINE_DIR}" || ! -f "${V3_FIXED_WORKER_SCRIPT}" || ! -f "${V3_FIXED_CONTROLLER_SCRIPT}" ]]; then
  echo "Controller pipeline or script path is missing" >&2
  exit 2
fi

cd "${V3_FIXED_PIPELINE_DIR}"
"${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 v3-fixed advance-controller \
  --profile "${V3_FIXED_PROFILE}" \
  --receipt "${V3_FIXED_SUBMISSION_RECEIPT}" \
  --log-root "${V3_FIXED_LOG_ROOT}" \
  --python-bin "${PYTHON_BIN}" \
  --worker-script "${V3_FIXED_WORKER_SCRIPT}" \
  --controller-script "${V3_FIXED_CONTROLLER_SCRIPT}" \
  --completed-wave "${V3_FIXED_COMPLETED_WAVE}"
