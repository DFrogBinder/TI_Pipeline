#!/bin/bash
#SBATCH --nodes=1
set -euo pipefail

: "${TI_PROPAGATION_CONFIG:?TI_PROPAGATION_CONFIG is required}"
: "${TI_PROPAGATION_PIPELINE_DIR:?TI_PROPAGATION_PIPELINE_DIR is required}"
: "${TI_PROPAGATION_SIMNIBS_MODULE:?TI_PROPAGATION_SIMNIBS_MODULE is required}"
: "${TI_PROPAGATION_PYTHON:?TI_PROPAGATION_PYTHON is required}"
: "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"

module purge
module use "$HOME/modules"
module load "$TI_PROPAGATION_SIMNIBS_MODULE"
export PYTHONNOUSERSITE=1
cd "$TI_PROPAGATION_PIPELINE_DIR"

"$TI_PROPAGATION_PYTHON" -m ti_current_repair.repeatability_v2.propagation_cli \
    simulate-task --config "$TI_PROPAGATION_CONFIG" \
    --task-index "$SLURM_ARRAY_TASK_ID"
