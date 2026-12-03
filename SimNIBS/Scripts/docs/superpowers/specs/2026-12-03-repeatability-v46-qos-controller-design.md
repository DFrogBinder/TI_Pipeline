# SimNIBS 4.6 Repeatability QOS-Safe Controller Design

## Intent

Resume the full 1,600-simulation SimNIBS 4.6 repeatability campaign after the eager launcher exceeded Stanage's `normal` QOS submitted-job limit. Preserve the completed scaffold and remesh work, validate it before reuse, and release every remaining stage automatically without changing the scientific scope or numerical settings.

## Goals

- Preserve the 10 completed scaffold tasks and 800 completed remesh simulations.
- Continue automatically from the existing partial `submitted_job_ids.tsv` receipt.
- Submit at most 800 array elements in a wave, leaving headroom below the 1,000 submitted-job QOS limit for controller and small dependent jobs.
- Validate each completed wave's artifacts before releasing the next wave.
- Record every accepted job immediately and refuse duplicate stage or controller submission.
- Keep the exact full scope: 10 subjects, two targets, two conditions, 40 repeats, 1,600 simulations and 3,200 component solves.

## Non-goals

- No changes to SimNIBS 4.6.0, conductivities, montages, ROI definitions, solver settings, resources, or `%50` array concurrency.
- No new meshing or FEM task types.
- No reduced pilot or smoke campaign.
- No deletion, overwrite, or resubmission of completed work.

## Constraints

- Stanage `normal` QOS permits at most 1,000 submitted jobs and 50 running jobs per user.
- HPC execution remains user-operated.
- The existing worker stage names and task-index mappings remain authoritative.
- The existing three-row partial receipt is valid historical state and must remain append-only.
- SimNIBS must remain `SimNIBS/4.6.0-foss-2025b`; simulation resources remain 8 CPUs, 32 GB, 08:00:00; analysis resources remain 1 CPU, 8 GB, 02:00:00.

## Approaches considered

1. **Eager dependency graph submission.** Rejected because Slurm counts every array element as a submitted job; `%50` limits running work but not the QOS submission count.
2. **Manual per-wave submission.** Safe but operationally fragile and requires repeated user intervention.
3. **Validated automatic release controllers.** Selected because it matches the repository's established workflow-controller pattern, keeps only one wave registered at a time, and fails closed before downstream work.

## Architecture

A Python controller module owns the stage-wave plan, receipt parsing and atomic append, artifact validation, duplicate detection, `sbatch` command construction, initial submission, partial-campaign attachment, and advancement. A small Slurm controller job loads the exact 4.6.0 module and invokes one advancement step. The shell launcher becomes a thin preflight/initial/resume interface.

The immutable scientific stage plan remains unchanged. Scheduling waves are an operational overlay:

1. scaffold plus both remesh arrays (already complete on the active campaign);
2. 800 remesh native-extraction tasks;
3. 20 fixed-cache tasks plus both 400-task fixed arrays;
4. 800 final native-extraction tasks;
5. derived-NIfTI QC indices 0--799;
6. derived-NIfTI QC indices 800--1599;
7. one final campaign-validation task.

The two QC waves both execute the existing `derived_nifti_qc` worker stage. Only their array index ranges differ.

## Validation and release rules

- A controller validates the expected output artifacts for the preceding wave before it submits the next wave.
- Existing first-wave state is accepted only when the receipt contains exactly the expected scaffold, left-remesh and right-remesh rows and the artifacts validate.
- A stage key may appear at most once in the receipt. Duplicate or malformed rows fail closed.
- The receipt is appended immediately after every accepted `sbatch` response. If later submission fails, earlier job IDs remain recorded.
- A controller is recorded before control returns to the caller. A recorded pending controller prevents another resume attachment.
- QOS-safe release planning counts array elements, scalar jobs and controller jobs; no release may exceed 800 array elements.
- Final validation is released only after all 1,600 QC artifacts pass coverage validation.

## Failure behavior

- Invalid or incomplete artifacts stop the controller and submit nothing downstream.
- Invalid `sbatch --parsable` output stops the release and preserves all prior receipt rows.
- A submission failure produces an immutable JSON failure record alongside the append-only TSV receipt.
- Resuming after a failed controller is explicit and refuses to bypass artifact validation.

