#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PACKAGE_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
SCRIPTS_DIR=$(cd "${PACKAGE_DIR}/../.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}
ACTION=${1:-preflight}
RECEIPT_WAS_EXPLICIT=${V2_SUBMISSION_RECEIPT+x}
EXPLICIT_RECEIPT_VALUE=${V2_SUBMISSION_RECEIPT-}
V2_LOG_ROOT=${V2_LOG_ROOT:-${SCRIPTS_DIR}/logs}
V2_SUBMISSION_RECEIPT=${V2_SUBMISSION_RECEIPT:-${V2_LOG_ROOT}/submitted_job_ids.tsv}

: "${V2_PROFILE:?Set V2_PROFILE to the isolated v2 operational profile JSON}"
: "${SIMNIBS_MODULE:?Set SIMNIBS_MODULE explicitly}"
: "${EXPECTED_SIMNIBS_VERSION:?Set EXPECTED_SIMNIBS_VERSION explicitly}"

if [[ "${EXPECTED_SIMNIBS_VERSION}" != "4.6.0" ]]; then
  echo "EXPECTED_SIMNIBS_VERSION must be 4.6.0" >&2
  exit 2
fi
if [[ "${SIMNIBS_MODULE}" != "SimNIBS/4.6.0-foss-2025b" ]]; then
  echo "SIMNIBS_MODULE must be SimNIBS/4.6.0-foss-2025b" >&2
  exit 2
fi
case ":${LOADEDMODULES:-}:" in
  *":${SIMNIBS_MODULE}:"*) ;;
  *)
    echo "The exact SimNIBS module is not loaded: ${SIMNIBS_MODULE}" >&2
    exit 2
    ;;
esac
export PYTHONNOUSERSITE=1
if ! "${PYTHON_BIN}" -c 'import simnibs, sys; sys.exit(0 if str(simnibs.__version__) == "4.6.0" else 2)'; then
  echo "Python does not resolve to the required SimNIBS 4.6.0 runtime" >&2
  exit 2
fi

cd "${SCRIPTS_DIR}"

run_preflight() {
  : "${V2_EVIDENCE:?Set V2_EVIDENCE to the preflight evidence JSON}"
  : "${V2_OUTPUT_ROOT:?Set V2_OUTPUT_ROOT to the new isolated production root}"
  "${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 preflight \
    --profile "${V2_PROFILE}" \
    --evidence "${V2_EVIDENCE}" \
    --output-root "${V2_OUTPUT_ROOT}"
}

case "${ACTION}" in
  preflight)
    run_preflight
    ;;
  run)
    : "${V2_RUN_CONFIRMATION:?Set V2_RUN_CONFIRMATION=submit-full-1600}"
    if [[ "${V2_RUN_CONFIRMATION}" != "submit-full-1600" ]]; then
      echo "V2_RUN_CONFIRMATION must equal submit-full-1600" >&2
      exit 2
    fi
    run_preflight
    mkdir -p "${V2_LOG_ROOT}"
    "${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 initial-submit \
      --profile "${V2_PROFILE}" \
      --receipt "${V2_SUBMISSION_RECEIPT}" \
      --log-root "${V2_LOG_ROOT}" \
      --simnibs-module "${SIMNIBS_MODULE}" \
      --python-bin "${PYTHON_BIN}" \
      --worker-script "${SCRIPT_DIR}/worker.slurm" \
      --controller-script "${SCRIPT_DIR}/controller.slurm"
    ;;
  resume)
    if [[ -z "${RECEIPT_WAS_EXPLICIT}" ]]; then
      echo "Set V2_SUBMISSION_RECEIPT explicitly when resuming an existing campaign" >&2
      exit 2
    fi
    if [[ ! -f "${V2_SUBMISSION_RECEIPT}" || -L "${V2_SUBMISSION_RECEIPT}" ]]; then
      echo "Existing submission receipt is missing or unsafe: ${V2_SUBMISSION_RECEIPT}" >&2
      exit 2
    fi
    mkdir -p "${V2_LOG_ROOT}"
    "${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 attach-controller \
      --profile "${V2_PROFILE}" \
      --receipt "${V2_SUBMISSION_RECEIPT}" \
      --log-root "${V2_LOG_ROOT}" \
      --simnibs-module "${SIMNIBS_MODULE}" \
      --python-bin "${PYTHON_BIN}" \
      --worker-script "${SCRIPT_DIR}/worker.slurm" \
      --controller-script "${SCRIPT_DIR}/controller.slurm"
    ;;
  retry-controller)
    if [[ -z "${RECEIPT_WAS_EXPLICIT}" ]]; then
      echo "Set V2_SUBMISSION_RECEIPT explicitly when retrying a controller" >&2
      exit 2
    fi
    : "${V2_COMPLETED_WAVE:?Set V2_COMPLETED_WAVE explicitly}"
    : "${V2_FAILED_CONTROLLER_JOB_ID:?Set V2_FAILED_CONTROLLER_JOB_ID explicitly}"
    if [[ ! -f "${V2_SUBMISSION_RECEIPT}" || -L "${V2_SUBMISSION_RECEIPT}" ]]; then
      echo "Existing submission receipt is missing or unsafe: ${V2_SUBMISSION_RECEIPT}" >&2
      exit 2
    fi
    mkdir -p "${V2_LOG_ROOT}"
    "${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 retry-controller \
      --profile "${V2_PROFILE}" \
      --receipt "${V2_SUBMISSION_RECEIPT}" \
      --log-root "${V2_LOG_ROOT}" \
      --simnibs-module "${SIMNIBS_MODULE}" \
      --python-bin "${PYTHON_BIN}" \
      --worker-script "${SCRIPT_DIR}/worker.slurm" \
      --controller-script "${SCRIPT_DIR}/controller.slurm" \
      --completed-wave "${V2_COMPLETED_WAVE}" \
      --failed-controller-job-id "${V2_FAILED_CONTROLLER_JOB_ID}"
    ;;
  recover-initial-wave)
    if [[ -z "${RECEIPT_WAS_EXPLICIT}" || -z "${EXPLICIT_RECEIPT_VALUE}" ]]; then
      echo "Set V2_SUBMISSION_RECEIPT explicitly to a non-empty new recovery receipt" >&2
      exit 2
    fi
    : "${V2_PREVIOUS_SUBMISSION_RECEIPT:?Set the immutable failed submission receipt explicitly}"
    : "${V2_RECOVERY_CONFIRMATION:?Set V2_RECOVERY_CONFIRMATION=recover-full-initial-wave-810}"
    if [[ "${V2_RECOVERY_CONFIRMATION}" != "recover-full-initial-wave-810" ]]; then
      echo "V2_RECOVERY_CONFIRMATION must equal recover-full-initial-wave-810" >&2
      exit 2
    fi
    if [[ ! -f "${V2_PREVIOUS_SUBMISSION_RECEIPT}" || -L "${V2_PREVIOUS_SUBMISSION_RECEIPT}" ]]; then
      echo "Previous submission receipt is missing or unsafe: ${V2_PREVIOUS_SUBMISSION_RECEIPT}" >&2
      exit 2
    fi
    if [[ "${V2_SUBMISSION_RECEIPT}" == "${V2_PREVIOUS_SUBMISSION_RECEIPT}" ]]; then
      echo "Recovery receipt must differ from the previous receipt" >&2
      exit 2
    fi
    if [[ -e "${V2_SUBMISSION_RECEIPT}" || -L "${V2_SUBMISSION_RECEIPT}" ]]; then
      echo "Recovery receipt already exists: ${V2_SUBMISSION_RECEIPT}" >&2
      exit 2
    fi
    "${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 validate-initial-recovery \
      --profile "${V2_PROFILE}" \
      --previous-receipt "${V2_PREVIOUS_SUBMISSION_RECEIPT}"
    mkdir -p "${V2_LOG_ROOT}"
    printf '%s\n' \
      "Scope:" \
      "  campaign: full SimNIBS 4.6 repeatability recovery" \
      "  subjects: 10" \
      "  initial-wave tasks: 810 (10 scaffolds, 400 left remesh, 400 right remesh)" \
      "  arrays: 0-9%10, 0-399%50, 0-399%50" \
      "  expected initial-wave outputs: 10 scaffold manifests and 800 simulation manifests" \
      "  valid existing outputs: verified and reused" \
      "  reduced scope: no"
    "${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 initial-submit \
      --profile "${V2_PROFILE}" \
      --receipt "${V2_SUBMISSION_RECEIPT}" \
      --log-root "${V2_LOG_ROOT}" \
      --simnibs-module "${SIMNIBS_MODULE}" \
      --python-bin "${PYTHON_BIN}" \
      --worker-script "${SCRIPT_DIR}/worker.slurm" \
      --controller-script "${SCRIPT_DIR}/controller.slurm"
    ;;
  *)
    echo "Usage: submit.sh [preflight|run|resume|retry-controller|recover-initial-wave]" >&2
    exit 2
    ;;
esac
