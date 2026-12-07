#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PACKAGE_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
SCRIPTS_DIR=$(cd "${PACKAGE_DIR}/../.." && pwd)
ACTION=${1:-preflight}
PYTHON_BIN=${PYTHON_BIN:-python}
SIMNIBS_MODULE=${SIMNIBS_MODULE:-SimNIBS/3.2.6-foss-2023a}
EXPECTED_SIMNIBS_VERSION=${EXPECTED_SIMNIBS_VERSION:-3.2.6}
RECEIPT_WAS_EXPLICIT=${V3_FIXED_SUBMISSION_RECEIPT+x}

: "${V3_FIXED_PROFILE:?Set V3_FIXED_PROFILE to the v3 operational profile JSON}"
: "${V3_FIXED_LOG_ROOT:?Set V3_FIXED_LOG_ROOT to the profile log_root}"
: "${V3_FIXED_CAMPAIGN_ROOT:?Set V3_FIXED_CAMPAIGN_ROOT to the profile campaign_root}"
V3_FIXED_SUBMISSION_RECEIPT=${V3_FIXED_SUBMISSION_RECEIPT:-${V3_FIXED_CAMPAIGN_ROOT}/submitted_job_ids.tsv}

if [[ "${SIMNIBS_MODULE}" != "SimNIBS/3.2.6-foss-2023a" ]]; then
  echo "SIMNIBS_MODULE must be SimNIBS/3.2.6-foss-2023a" >&2
  exit 2
fi
if [[ "${EXPECTED_SIMNIBS_VERSION}" != "3.2.6" ]]; then
  echo "EXPECTED_SIMNIBS_VERSION must be 3.2.6" >&2
  exit 2
fi
case ":${LOADEDMODULES:-}:" in
  *":${SIMNIBS_MODULE}:"*) ;;
  *)
    echo "The exact SimNIBS module is not loaded: ${SIMNIBS_MODULE}" >&2
    exit 2
    ;;
esac

export PIPELINE_DIR="${SCRIPTS_DIR}"
# shellcheck source=/dev/null
source "${SCRIPTS_DIR}/simnibs_326_repeatability/hpc/activate_compat.sh"
export PYTHONNOUSERSITE=1
if ! "${PYTHON_BIN}" -c 'import simnibs, sys; sys.exit(0 if str(simnibs.__version__) == "3.2.6" else 2)'; then
  echo "Python does not resolve to the required SimNIBS 3.2.6 runtime" >&2
  exit 2
fi
cd "${SCRIPTS_DIR}"

run_preflight() {
  : "${V3_FIXED_EVIDENCE:?Set V3_FIXED_EVIDENCE to the runtime evidence JSON}"
  "${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 v3-fixed preflight \
    --profile "${V3_FIXED_PROFILE}" \
    --evidence "${V3_FIXED_EVIDENCE}"
}

controller_args=(
  --profile "${V3_FIXED_PROFILE}"
  --receipt "${V3_FIXED_SUBMISSION_RECEIPT}"
  --log-root "${V3_FIXED_LOG_ROOT}"
  --python-bin "${PYTHON_BIN}"
  --worker-script "${SCRIPT_DIR}/worker.slurm"
  --controller-script "${SCRIPT_DIR}/controller.slurm"
)

case "${ACTION}" in
  probe-runtime)
    : "${V3_FIXED_EVIDENCE:?Set V3_FIXED_EVIDENCE to a new evidence path}"
    : "${V3_FIXED_REQUIRED_STORAGE_BYTES:?Set the audited required byte count}"
    "${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 v3-fixed probe-runtime \
      --profile "${V3_FIXED_PROFILE}" \
      --evidence-output "${V3_FIXED_EVIDENCE}" \
      --required-storage-bytes "${V3_FIXED_REQUIRED_STORAGE_BYTES}"
    ;;
  preflight)
    run_preflight
    ;;
  run)
    : "${V3_FIXED_RUN_CONFIRMATION:?Set V3_FIXED_RUN_CONFIRMATION=submit-full-800-fixed}"
    if [[ "${V3_FIXED_RUN_CONFIRMATION}" != "submit-full-800-fixed" ]]; then
      echo "V3_FIXED_RUN_CONFIRMATION must equal submit-full-800-fixed" >&2
      exit 2
    fi
    run_preflight
    printf '%s\n' \
      "Scope:" \
      "  campaign: SimNIBS 3.2.6 exact fixed geometry" \
      "  caches: 20 pair-specific caches" \
      "  fixed simulations: 800" \
      "  component solves: 1600" \
      "  segmentation, remeshing, electrode placement: none" \
      "  reduced scope: no"
    "${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 v3-fixed initial-submit \
      "${controller_args[@]}"
    ;;
  resume)
    if [[ -z "${RECEIPT_WAS_EXPLICIT}" ]]; then
      echo "Set V3_FIXED_SUBMISSION_RECEIPT explicitly when resuming" >&2
      exit 2
    fi
    if [[ ! -f "${V3_FIXED_SUBMISSION_RECEIPT}" || -L "${V3_FIXED_SUBMISSION_RECEIPT}" ]]; then
      echo "Existing submission receipt is missing or unsafe" >&2
      exit 2
    fi
    recovery_args=()
    if [[ -n "${V3_FIXED_RECOVERY_STAGE:-}" ]]; then
      : "${V3_FIXED_RECOVERY_CONFIRMATION:?Set V3_FIXED_RECOVERY_CONFIRMATION=recover-exact-invalid-indices}"
      if [[ "${V3_FIXED_RECOVERY_CONFIRMATION}" != "recover-exact-invalid-indices" ]]; then
        echo "V3_FIXED_RECOVERY_CONFIRMATION must equal recover-exact-invalid-indices" >&2
        exit 2
      fi
      recovery_args+=(--recover-stage "${V3_FIXED_RECOVERY_STAGE}")
      if [[ -n "${V3_FIXED_FAILED_CONTROLLER_JOB_ID:-}" ]]; then
        recovery_args+=(--failed-controller-job-id "${V3_FIXED_FAILED_CONTROLLER_JOB_ID}")
      fi
    fi
    "${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 v3-fixed resume \
      "${controller_args[@]}" "${recovery_args[@]}"
    ;;
  retry-controller)
    if [[ -z "${RECEIPT_WAS_EXPLICIT}" ]]; then
      echo "Set V3_FIXED_SUBMISSION_RECEIPT explicitly when retrying" >&2
      exit 2
    fi
    : "${V3_FIXED_COMPLETED_WAVE:?Set V3_FIXED_COMPLETED_WAVE explicitly}"
    : "${V3_FIXED_FAILED_CONTROLLER_JOB_ID:?Set the failed controller job ID}"
    "${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 v3-fixed retry-controller \
      "${controller_args[@]}" \
      --completed-wave "${V3_FIXED_COMPLETED_WAVE}" \
      --failed-controller-job-id "${V3_FIXED_FAILED_CONTROLLER_JOB_ID}"
    ;;
  validate-campaign)
    "${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 v3-fixed validate-campaign \
      --profile "${V3_FIXED_PROFILE}"
    ;;
  *)
    echo "Usage: submit.sh [probe-runtime|preflight|run|resume|retry-controller|validate-campaign]" >&2
    exit 2
    ;;
esac
