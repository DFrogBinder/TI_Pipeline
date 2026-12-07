# SimNIBS 3.2.6 Exact Fixed-Geometry Reuse Map

**Date:** 7 December 2026  
**Status:** implementation boundary approved; no HPC submission authorised  
**Branch:** `fix/simnibs326-fixed-geometry-v2`  
**Base commit:** `f4437e5a5dc2bf1d7f10f52089c9d35506fe163c`

## Scientific source boundary

The replacement fixed arm belongs to the harmonised corrected-label SimNIBS
3.2.6 field-comparison branch. Its canonical scientific files are the
`simnibs326` remesh cells under the completed consolidated dataset:

```text
/mnt/parscratch/users/cop23bi/final_132_repeatability_combined_dataset_v1/
  data/simnibs326/<target>/<subject>_repeatability/remesh/
    repeats/repeat_<001..040>/<subject>/
      task_manifest.json
      anat/SimNIBS/Output/<subject>/
        <subject>_TDCS_1_scalar.msh
        <subject>_TDCS_2_scalar.msh
        TI.msh
```

The native headreco repetitions remain the separate segmentation-repeatability
branch. They are not cache sources for this field-comparison replacement.

The canonical cohort is the 9+1 set:

```text
sub-CC110174 sub-CC121144 sub-CC310407 sub-CC320616 sub-CC420071
sub-CC410432 sub-CC510415 sub-CC520127 sub-CC610631 sub-CC720941
```

The source manifests must record SimNIBS 3.2.6 and the backend
`simnibs-3.2.6-harmonized-corrected-label-v2`. Source data remain read only.

## Exact execution scope

- 10 participants.
- Two targets: left hippocampus and right M1.
- Fixed condition only.
- 40 repetitions per participant-target cell.
- 20 representative-repeat selections and cache manifests.
- 40 immutable pair-specific cache meshes.
- 800 fixed simulations and 1,600 component FEM solves.
- 800 native extraction tasks and one final validator.
- No segmentation, head-model construction, head remeshing or electrode
  placement in the replacement execution path.

## Reuse map

| Required capability | Proven source | Reuse decision | Exact delta |
|---|---|---|---|
| Representative repeat selection | `repeatability_v2.cache.select_representative_repeat` | Direct reuse | None: nearest native target-ROI spatial median; lowest repeat breaks a tie. |
| Selection metrics | Completed native-float64 historical extraction | Selection-only reuse | Validate the completed extraction receipt and every selected row against its source `TI.msh` SHA-256. `preliminary=true` remains and forbids use as a final result. |
| Remesh discovery | `repeatability_v2.historical.discover_task_runs` | Extract a version-specific inventory adapter | Restrict to `simnibs326`, `remesh`, canonical 9+1 cohort and harmonised runtime; require two component meshes and the task manifest for each of 800 runs. |
| Pair cache construction | `repeatability_v2.cache.prepare_pair_caches` | Minimal version-neutral extension | Accept explicit expected segmentation/backend provenance instead of the current hard-coded 4.0.1 policy; preserve existing 4.6 defaults. |
| Result-field removal and geometry hashing | `SimNIBS46Adapter.strip_result_fields` and `geometry_sha256` | Shared implementation | Bind through `SimNIBS326Adapter`; runtime probe must prove v3 mesh I/O compatibility. |
| Fixed task mapping | `v3_audit.run_v3_fixed_replacement_task` | Complete existing implementation | Preserve `0..799`: target blocks of 400, canonical subject order, then repeats 1..40. |
| Solver-only task execution | `execution.run_fixed_task` | Direct reuse | Bind expected version 3.2.6 and harmonised source provenance. The callable surface contains only geometry hash, direct solve and TI combination; no placement callback. |
| Existing-mesh FEM | `SimNIBS46Adapter.solve_existing_mesh` | Narrow v3 adapter | Resolve v3 import locations and signature differences for `ElementData`, `fem.tdcs` and `calc_fields`; never invoke `SESSION`, `add_tdcslist` or electrode placement. |
| Maximum TI envelope | `simnibs_326_repeatability.simulation_runner.max_ti` | Extract/shared pure function | Use the established Grossman implementation when v3 lacks `simnibs.utils.TI_utils.get_maxTI`; verify against fixed vector fixtures. |
| Native extraction | `repeatability_v2.native_pipeline` and extraction tables | Reuse | Run against the new native component and TI `.msh` files; float64 is authoritative. |
| Receipt persistence | `production_controller.initialize_submission_receipt`, `read_submission_receipt`, `append_receipt_row` | Direct reuse | No receipt-format change. |
| Staged release and resumption | `production_controller` wave/controller primitives | Configure or minimally extract generic helpers | New v3 graph only; preserve 4.6 wave commands byte-for-byte in regression tests. |
| Runtime compatibility | `simnibs_326_repeatability/hpc/activate_compat.sh` | Direct reuse | Preserve bounded NumPy aliases and NiBabel compatibility; caller owns shell options. |
| Worker failure handling | `simnibs_326_repeatability/hpc/simulation_array.slurm` | Adapt validated pattern | Preserve 8 CPU, 32 GB, 8 hours, `%50`, one retry, append-only logs and exact array-element requeue. Remove MATLAB/headreco requirements because this arm runs no segmentation or meshing. |
| Final validation | `campaign_validation` invariants | Version-specific validator reusing shared primitives | Require 20 caches, 800 task manifests, 1,600 component fields, 800 TI fields, 1,600 geometry rows, invariant pair geometry and zero placement events. |

## Proven 3.2.6 runtime contract retained

- Module: `SimNIBS/3.2.6-foss-2023a`.
- Compatibility bootstrap: `simnibs_326_repeatability/hpc/activate_compat.sh`.
- Partition: `sheffield`.
- Per simulation task: 8 CPUs, 32 GB, 8 hours.
- Maximum concurrent simulation tasks: 50.
- Retry: one bounded retry after the first attempt.
- Requeue target: `${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}`.
- Logs: append-only Slurm output plus timestamped attempt logs.

The prior MATLAB/2023b and CAT12 overlay were required for headreco. They are
not part of this solver-only arm and must not be loaded merely by copying the
old launcher.

## Concrete compatibility boundaries

The installed 3.2.6 module must be probed before production submission. Local
code does not assume these unresolved runtime details:

1. Mesh I/O may import from `simnibs.mesh_io` or `simnibs.msh.mesh_io`.
2. `fem.tdcs` must expose the existing-mesh parameters `mesh`, `cond`,
   `currents` and `electrode_surface_tags`; optional `n_workers`, `units` and
   `solver_options` are passed only if supported.
3. `mesh_io.ElementData` constructor keywords differ between versions; the v3
   adapter must construct conductivity data using the probed signature and bind
   it to the mesh explicitly when required.
4. `fem.calc_fields` must accept the potential plus field selector and
   conductivity. `units` is passed only if supported.
5. Cache preparation requires source-mesh conductivity and electrode-surface
   tag metadata. These values must be derived from and validated against the
   selected source manifest/mesh; no tag or current may be guessed from a file
   name.
6. The installed v3 package may lack `simnibs.utils.TI_utils.get_maxTI`; the
   established pure Grossman implementation is the approved fallback.
7. Native field read/write must preserve float64 arrays under the real module.

Failure of any probe is a preflight refusal, not permission to change the
module or reconstruct electrodes.

## Cache-selection data policy

The completed historical native extraction may be used only to select the
representative source repeat because it already contains:

- exact `simnibs326`, target, subject, condition and repeat identity;
- `ti_target` native-mesh outcome rows;
- `stored_field_dtype=float64` and `analysis_dtype=float64`;
- absolute source `.msh` paths and SHA-256 values.

The selection adapter must require 40 unique remesh rows for every
participant-target cell, validate all 800 source hashes, and bind its derived
selection plan to the collection receipt. These rows remain preliminary and
cannot be copied into the final results package. The replacement fixed fields
receive fresh native extraction and final validation.

## New code justified by missing capability

The repository lacks a production profile and stage graph for a fixed-only,
harmonised 3.2.6 campaign. New code is limited to:

- a hash-bound v3 fixed operational profile;
- a complete source inventory/cache-plan adapter;
- v3 FEM and TI compatibility methods where shared calls are incompatible;
- a fixed-only stage graph and worker/controller wrappers;
- a v3-specific final validator and runtime probe.

No parallel cache algorithm, simulation runner, receipt format or retry model
will be introduced.

## Operational delta requiring later user review

Old v3 fixed path: reuse one head mesh but build electrode geometry again in
every repetition through the session API.

New path: select one existing harmonised remesh repetition per
participant-target, strip fields from its two electrode-augmented component
meshes, hash and freeze those pair meshes, then call the existing-mesh FEM
solver twice per repetition. The production delta is exactly 800 fixed
simulations and 1,600 component solves in new isolated roots. No HPC command is
authorised by this document.
