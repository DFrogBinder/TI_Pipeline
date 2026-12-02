#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PACKAGE_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
SCRIPTS_DIR=$(cd "${PACKAGE_DIR}/../.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}
ACTION=${1:-preflight}
V2_LOG_ROOT=${V2_LOG_ROOT:-${SCRIPTS_DIR}/logs}
V2_SUBMISSION_RECEIPT=${V2_SUBMISSION_RECEIPT:-${V2_LOG_ROOT}/submitted_job_ids.tsv}

: "${V2_PROFILE:?Set V2_PROFILE to the isolated v2 operational profile JSON}"
: "${V2_EVIDENCE:?Set V2_EVIDENCE to the preflight evidence JSON}"
: "${V2_OUTPUT_ROOT:?Set V2_OUTPUT_ROOT to the new isolated production root}"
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
  "${PYTHON_BIN}" -m ti_current_repair.repeatability_v2 preflight \
    --profile "${V2_PROFILE}" \
    --evidence "${V2_EVIDENCE}" \
    --output-root "${V2_OUTPUT_ROOT}"
}

if [[ "${ACTION}" == "preflight" ]]; then
  run_preflight
  exit 0
fi

if [[ "${ACTION}" != "run" ]]; then
  echo "Usage: submit.sh [preflight|run]" >&2
  exit 2
fi

: "${V2_RUN_CONFIRMATION:?Set V2_RUN_CONFIRMATION=submit-full-1600}"
if [[ "${V2_RUN_CONFIRMATION}" != "submit-full-1600" ]]; then
  echo "V2_RUN_CONFIRMATION must equal submit-full-1600" >&2
  exit 2
fi
run_preflight
mkdir -p "${V2_LOG_ROOT}"
if [[ -e "${V2_SUBMISSION_RECEIPT}" ]]; then
  echo "Refusing duplicate submission; receipt already exists: ${V2_SUBMISSION_RECEIPT}" >&2
  exit 2
fi
printf 'stage\tjob_id\tdependency\n' > "${V2_SUBMISSION_RECEIPT}"

worker="${SCRIPT_DIR}/worker.slurm"
submit_stage() {
  local stage=$1
  local tasks=$2
  local concurrency=$3
  local cpus=$4
  local memory=$5
  local walltime=$6
  local dependency=${7:-}
  local args=(
    --parsable
    "--array=0-$((tasks - 1))%${concurrency}"
    "--cpus-per-task=${cpus}"
    "--mem=${memory}G"
    "--time=${walltime}"
    "--job-name=repv2-${stage}"
    "--output=${V2_LOG_ROOT}/%x-%A_%a.out"
    "--error=${V2_LOG_ROOT}/%x-%A_%a.err"
    "--export=ALL,V2_STAGE=${stage},V2_PROFILE=${V2_PROFILE}"
  )
  if [[ -n "${dependency}" ]]; then
    args+=("--dependency=afterok:${dependency}")
  fi
  local submission
  local job_id
  submission=$(sbatch "${args[@]}" "${worker}")
  job_id=${submission%%;*}
  if [[ ! "${job_id}" =~ ^[0-9]+$ ]]; then
    echo "Invalid sbatch --parsable response for ${stage}: ${submission}" >&2
    return 2
  fi
  printf '%s\n' "${job_id}"
}

scaffolds=$(submit_stage subject_scaffold_preparation 10 10 8 32 08:00:00)
printf 'subject_scaffolds\t%s\t\n' "${scaffolds}" >> "${V2_SUBMISSION_RECEIPT}"
left_remesh=$(submit_stage left_hippocampus_remesh 400 50 8 32 08:00:00 "${scaffolds}")
printf 'left_remesh\t%s\tafterok:%s\n' "${left_remesh}" "${scaffolds}" >> "${V2_SUBMISSION_RECEIPT}"
right_remesh=$(submit_stage right_m1_remesh 400 50 8 32 08:00:00 "${scaffolds}")
printf 'right_remesh\t%s\tafterok:%s\n' "${right_remesh}" "${scaffolds}" >> "${V2_SUBMISSION_RECEIPT}"
remesh_extract=$(submit_stage remesh_native_extraction_validation 800 50 1 8 02:00:00 "${left_remesh}:${right_remesh}")
printf 'remesh_extract\t%s\tafterok:%s:%s\n' "${remesh_extract}" "${left_remesh}" "${right_remesh}" >> "${V2_SUBMISSION_RECEIPT}"
cache=$(submit_stage fixed_cache_preparation 20 20 1 8 02:00:00 "${remesh_extract}")
printf 'cache\t%s\tafterok:%s\n' "${cache}" "${remesh_extract}" >> "${V2_SUBMISSION_RECEIPT}"
left_fixed=$(submit_stage left_hippocampus_fixed 400 50 8 32 08:00:00 "${cache}")
printf 'left_fixed\t%s\tafterok:%s\n' "${left_fixed}" "${cache}" >> "${V2_SUBMISSION_RECEIPT}"
right_fixed=$(submit_stage right_m1_fixed 400 50 8 32 08:00:00 "${cache}")
printf 'right_fixed\t%s\tafterok:%s\n' "${right_fixed}" "${cache}" >> "${V2_SUBMISSION_RECEIPT}"
final_extract=$(submit_stage final_native_extraction_geometry_validation 800 50 1 8 02:00:00 "${left_fixed}:${right_fixed}")
printf 'final_extract\t%s\tafterok:%s:%s\n' "${final_extract}" "${left_fixed}" "${right_fixed}" >> "${V2_SUBMISSION_RECEIPT}"
qc=$(submit_stage derived_nifti_qc 1600 50 1 8 02:00:00 "${final_extract}")
printf 'derived_qc\t%s\tafterok:%s\n' "${qc}" "${final_extract}" >> "${V2_SUBMISSION_RECEIPT}"
final_validation=$(submit_stage final_campaign_validation 1 1 1 8 02:00:00 "${qc}")
printf 'final_validation\t%s\tafterok:%s\n' "${final_validation}" "${qc}" >> "${V2_SUBMISSION_RECEIPT}"

printf '%s\n' \
  "subject_scaffolds=${scaffolds}" \
  "left_remesh=${left_remesh}" \
  "right_remesh=${right_remesh}" \
  "remesh_extract=${remesh_extract}" \
  "cache=${cache}" \
  "left_fixed=${left_fixed}" \
  "right_fixed=${right_fixed}" \
  "final_extract=${final_extract}" \
  "derived_qc=${qc}" \
  "final_validation=${final_validation}" \
  "submission_receipt=${V2_SUBMISSION_RECEIPT}"

