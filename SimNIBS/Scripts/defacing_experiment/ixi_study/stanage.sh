#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  preflight|submit|status|resume|validate) ;;
  *) echo "Usage: stanage.sh {preflight|submit|status|resume|validate} /absolute/data/root" >&2
     exit 2 ;;
esac
[[ ${2:-} == /* && $# == 2 ]] || { echo "An absolute data root is required" >&2; exit 2; }
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
module purge
module use "${HOME}/modules"
module load SimNIBS/4.6.0-foss-2025b
export PYTHONNOUSERSITE=1
args=("$1" --data-root "$2")
if [[ $1 == preflight ]]; then
  args+=(--stanage)
fi
exec python -m defacing_experiment.ixi_study "${args[@]}"
