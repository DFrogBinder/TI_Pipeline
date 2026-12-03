#!/usr/bin/env bash
#SBATCH --partition=sheffield
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --open-mode=append

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PACKAGE_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
SCRIPTS_DIR=$(cd "${PACKAGE_DIR}/../.." && pwd)

: "${V2_PROFILE:?V2_PROFILE is required}"
: "${V2_SUBMISSION_RECEIPT:?V2_SUBMISSION_RECEIPT is required}"
: "${V2_COMPLETED_WAVE:?V2_COMPLETED_WAVE is required}"
: "${V2_LOG_ROOT:?V2_LOG_ROOT is required}"
: "${SIMNIBS_MODULE:?SIMNIBS_MODULE is required}"
: "${EXPECTED_SIMNIBS_VERSION:?EXPECTED_SIMNIBS_VERSION is required}"
PYTHON_BIN=${PYTHON_BIN:-python}

if [[ "${EXPECTED_SIMNIBS_VERSION}" != "4.6.0" ]]; then
  echo "Expected SimNIBS 4.6.0, received ${EXPECTED_SIMNIBS_VERSION}" >&2
  exit 2
fi
if [[ "${SIMNIBS_MODULE}" != "SimNIBS/4.6.0-foss-2025b" ]]; then
  echo "Expected module SimNIBS/4.6.0-foss-2025b, received ${SIMNIBS_MODULE}" >&2
  exit 2
fi

module purge
module use "${HOME}/modules"
module load "${SIMNIBS_MODULE}"
export PYTHONNOUSERSITE=1
if ! "${PYTHON_BIN}" -c 'import simnibs, sys; sys.exit(0 if str(simnibs.__version__) == "4.6.0" else 2)'; then
  echo "Controller Python does not resolve to SimNIBS 4.6.0" >&2
  exit 2
fi

cd "${SCRIPTS_DIR}"
"${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 advance-controller \
  --profile "${V2_PROFILE}" \
  --receipt "${V2_SUBMISSION_RECEIPT}" \
  --log-root "${V2_LOG_ROOT}" \
  --simnibs-module "${SIMNIBS_MODULE}" \
  --python-bin "${PYTHON_BIN}" \
  --worker-script "${SCRIPT_DIR}/worker.slurm" \
  --controller-script "${SCRIPT_DIR}/controller.slurm" \
  --completed-wave "${V2_COMPLETED_WAVE}"
