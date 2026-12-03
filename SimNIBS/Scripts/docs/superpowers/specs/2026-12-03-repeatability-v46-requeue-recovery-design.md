# SimNIBS 4.6 Repeatability Requeue Recovery Design

## Intent

Resume the full ten-subject SimNIBS 4.6 repeatability campaign without replacing its scientific stage graph or recomputing validated outputs. A failed worker must never be reported as successful merely because its Slurm requeue request failed.

## Scope

- Ten canonical repeatability subjects.
- Left hippocampus and right M1.
- Remesh and fixed-mesh conditions.
- Forty repeats per participant-target-condition cell.
- 1,600 simulations and 3,200 component solves.
- Preserve the existing SimNIBS 4.6 module, resources, paths, output roots, stage mappings, validation contracts and scientific settings.

## Approaches

1. **Reuse the current v2 wave controller and the proven checked-requeue pattern (selected).** The controller already failed closed on the missing scaffold and its explicit repository paths were verified on Stanage. Adapt the checked `scontrol requeue` handling from `CamCan_Experiment/HPC_scripts/my_jobArray.slurm`; restart the initial wave with a new receipt so completed artifacts are reused by the existing resumable task functions.
2. Port the complete historical staged controller into repeatability v2. This would duplicate the current stage mapping and validation interfaces and introduce a larger untested change.
3. Manually submit only the visibly missing task. This assumes the first missing manifest is the only incomplete artifact and bypasses full-wave recovery validation.

## Reuse Map

| Capability | Proven source | Reuse decision |
|---|---|---|
| Failed requeue detection | `CamCan_Experiment/HPC_scripts/my_jobArray.slurm` | Adapt its capture-and-check pattern in the v2 worker. |
| Scientific stage mapping | `ti_current_repair/repeatability_v2/orchestration.py` and `worker.py` | Reuse unchanged. |
| Existing-output resumption | `scaffold.py` and `execution.py` | Reuse unchanged; valid manifests return `resumed_valid_output`. |
| QOS-safe wave release | `production_controller.py` | Reuse unchanged; it already limits submitted slots and validates before release. |
| Artifact validation | `campaign_validation.py` | Reuse unchanged; it correctly detected the missing scaffold. |
| Recovery submission | Existing `initial-submit` command | Use a new receipt path; preserve the failed receipt and output roots. |

## Behaviour

When a worker command fails on its first attempt, the worker requests its single allowed Slurm requeue using the exact array-element identifier (`SLURM_ARRAY_JOB_ID_SLURM_ARRAY_TASK_ID`). It exits successfully only if Slurm accepts that request. If `scontrol requeue` fails, the worker emits the scheduler error and exits nonzero, preventing `afterok` controllers from treating missing artifacts as complete.

Recovery uses the existing full initial wave through a narrow `recover-initial-wave` wrapper: 10 scaffold tasks plus 400 left-remesh and 400 right-remesh tasks, with a validation controller. The wrapper requires the old immutable receipt, a distinct new receipt path and an explicit full-scope confirmation token. Before delegation, it verifies the old receipt schema and required initial-wave stages, binds the receipt to the operational profile's campaign directory and checks for existing campaign-attempt evidence. The new receipt is reserved atomically before any job is submitted, so concurrent launchers cannot both pass the existence check. Valid outputs are verified and reused. Tasks with missing stable manifests and clean task roots create new append-only attempts; corrupt manifests or unexpected entries fail closed. The original receipt and failed controller logs remain unchanged.

## Non-goals

- No changes to segmentation, meshing, stimulation, ROI extraction or statistical analysis.
- No reduced pilot or one-subject campaign.
- No automatic HPC submission by the local agent.
- No deletion or overwrite of existing results or receipts.

## Validation

- An integration-style shell test must demonstrate that a failed `scontrol requeue` produces a nonzero worker exit.
- A companion test must preserve the successful-requeue exit behaviour.
- The requeue tests must verify the exact array-element identifier and never a whole-array placeholder.
- A launcher test must prove recovery delegates to `initial-submit`, requires distinct old/new receipts and refuses an existing new receipt.
- Concurrent receipt initialization and old-receipt campaign binding must fail closed.
- Existing repeatability-v2 tests, `bash -n`, ShellCheck when available, and diff review must pass.
