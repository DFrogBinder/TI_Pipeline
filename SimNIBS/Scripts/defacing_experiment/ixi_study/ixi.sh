#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec "${IXI_PYTHON:-python}" -m defacing_experiment.ixi_study "$@"
