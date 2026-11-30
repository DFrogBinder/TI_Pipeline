#!/bin/bash
set -euo pipefail

PIPELINE_DIR_DEFAULT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PIPELINE_DIR="${TI_PROPAGATION_PIPELINE_DIR:-$PIPELINE_DIR_DEFAULT}"
CONFIG_DEFAULT="$PIPELINE_DIR/ti_current_repair/repeatability_v2/configs/uncorrected_v401_propagation.example.json"
CONFIG="${TI_PROPAGATION_CONFIG:-$CONFIG_DEFAULT}"

cd "$PIPELINE_DIR"
python3 -m ti_current_repair.repeatability_v2.propagation_cli submit \
    --config "$CONFIG" "$@"
