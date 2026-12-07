# Repeatability pipeline v2

This package is the isolated implementation of the approved native-mesh
repeatability rewrite. Existing v1 scripts and historical SimNIBS 3.2.6/4.0.1
sources are not modified.

## Historical component extraction for abstract pre-screening

The historical launcher extracts existing native TI and pair-1 component
fields from the completed consolidated SimNIBS 3.2.6 and 4.0.1 dataset. It
performs no meshing and no FEM simulation. It is separate from the SimNIBS 4.6
production launcher and creates an explicitly preliminary analysis package.

After pulling the branch on the HPC, the user runs the read-only preflight:

```bash
cd /path/to/TI_Pipeline/SimNIBS/Scripts
bash ti_current_repair/repeatability_v2/historical_hpc/submit.sh
```

This verifies the consolidation completion receipt, all 3,200 source records,
the common optimizer-atlas contract for both versions, native float64 mesh
reading, and pair-1 anode surface tag 2101. It creates nothing and submits
nothing. Only after it passes, the user can explicitly submit both extraction
arrays and their dependent collectors:

```bash
bash ti_current_repair/repeatability_v2/historical_hpc/submit.sh --submit
```

Defaults may be overridden with `DATASET_ROOT`, `OUTPUT_ROOT`, and
`V4_ATLAS_DIR`. Despite that legacy variable name, it supplies the anatomical
optimizer atlas for both SimNIBS 3.2.6 and 4.0.1. The expected default is
`/mnt/parscratch/users/cop23bi/ZIPs/atlases`; the consolidated v3
`harmonized_label.nii.gz` is a tissue map and is not used as a target atlas.
A missing atlas or native target-support mismatch fails during the read-only
preflight. HPC execution remains user-only.

## SimNIBS 3.2.6 exact fixed-geometry replacement

The v3 replacement is a separate, fail-closed campaign over the harmonised
corrected-label remesh results. It does not use the native-headreco
segmentation repetitions. For each of the 20 participant-target cells, the
nearest native TI target-ROI spatial median (lowest repeat on a tie) selects
one existing remesh realisation. Its two electrode-augmented component meshes
are stripped of result fields once and cached. Forty direct existing-mesh FEM
repetitions then reuse those exact pair-specific geometries. This produces 20
caches, 800 fixed simulations, 1,600 component solves and 800 TI envelopes;
segmentation, remeshing and electrode placement are unavailable in this path.

The operational profile pins the consolidated dataset completion receipt,
the preliminary native-float64 selection tables and receipt, the 1,600-row
geometry audit, all ten anatomical atlases and four new mutually isolated
roots. Preliminary historical values are used only to select the cache source;
all reported replacement metrics are freshly extracted from the new native
`.msh` outputs. The profile is loaded in new-root mode for the runtime probe
and preflight, and in existing-root mode only for workers, controllers,
resumption and final validation.

Create that profile with the audited builder rather than editing JSON by hand:

```bash
python -m ti_current_repair.repeatability_v2 v3-fixed prepare-profile \
  --dataset-root /absolute/read-only/consolidated-dataset \
  --selection-receipt /absolute/read-only/selection/collection_receipt.json \
  --atlas-root /absolute/read-only/atlases \
  --cache-root /absolute/new/v3-fixed-cache \
  --output-root /absolute/new/v3-fixed-native \
  --campaign-root /absolute/new/v3-fixed-campaign \
  --log-root /absolute/new/v3-fixed-logs \
  --profile-output /absolute/config/v3-fixed-profile.json
```

The builder hashes all 800 TI meshes, 1,600 component meshes, 800 source
manifests and ten atlases before writing the profile. The profile file itself
must remain outside the four production roots; none of those roots is created
by profile preparation.

The user-operated launcher is `v3_fixed_hpc/submit.sh`. Its actions are
`probe-runtime`, `preflight`, `run`, `resume`, `retry-controller` and
`validate-campaign`. The exact runtime is `SimNIBS/3.2.6-foss-2023a` plus the
established `simnibs_326_repeatability/hpc/activate_compat.sh` shim. The
runtime probe performs no production FEM solve: it verifies existing-mesh
solver signatures, mesh I/O, native float64 round-trip behaviour, the
maximum-envelope fixture, the full hash-bound source inventory and available
storage. Runtime evidence must be written outside all four new production
roots so that preflight can still prove they are new.

`preflight` creates no campaign artifact and submits no job. `run` reruns that
preflight and requires the exact token
`V3_FIXED_RUN_CONFIRMATION=submit-full-800-fixed`. It releases only the
20-task cache wave and its dependent controller. Subsequent controllers
validate complete artifacts before releasing the `%50` 800-task fixed wave,
then the 800-task native extraction and final validator. Fixed tasks retain
the established 8 CPU, 32 GB and 8 hour settings. Every accepted job ID is
fsynced immediately to the single profile-bound append-only receipt.

Plain `resume` restores only an incomplete recorded wave or missing
controller. Artifact recovery additionally requires
`V3_FIXED_RECOVERY_STAGE`, the confirmation token
`recover-exact-invalid-indices`, and, for controller-owned cache/fixed waves,
the latest recorded failed controller job ID. Recovery hashes and validates
the relevant artifacts, writes a separate audit receipt and submits a sparse
array containing only the exact invalid task indices. Original job rows,
attempt directories and append-mode logs remain preserved. Invalid stable
fixed manifests are copied into the new attempt before replacement, while an
invalid cache cell is moved under the cache root's `_superseded` tree before
being rebuilt. The recovery-only worker flag enabling those replacements is
absent from normal production waves. If a recovery worker was accepted but
its continuation controller or dependent final validator was not, `resume`
attaches only that missing job from the recorded recovery audit instead of
submitting another sparse array. A blanket second 800-task submission under
another receipt is not supported.

## Scientific contract

- Meshing and simulation use SimNIBS 4.6.0 for the canonical 9+1 cohort, two
  targets, two conditions, and 40 repeats. The approved corrected CHARM label
  maps originate from SimNIBS 4.0.1, so this is explicitly a mixed-provenance
  4.6 remeshing/simulation condition, not independent 4.6 segmentation.
- Native `.msh` `ElementData` stored and analysed as float64 is authoritative.
  NIfTI output is float32 qualitative QC under `_derived_qc` only.
- A one-per-subject SimNIBS 4.6 CHARM segmentation supplies registration
  support only. Before CHARM creates the EEG cap, the generated label is
  replaced by the exact hash-verified approved corrected map, matching the
  established 4.0.1 corrected-map workflow. CHARM then creates one temporary,
  unsimulated corrected-label mesh for cap generation and structural QC; that
  mesh is deleted after validation. The schema-3 scaffold receipt records this
  order and the hashes of both the installed corrected label and resulting cap.
- Every remesh repeat calls SimNIBS 4.6 `meshmesh` directly on the approved
  corrected map with the installation `charm.ini`, then rebuilds both
  electrode pairs. It does not rerun segmentation.
- Fixed repeats solve the two immutable, pair-specific electrode-augmented
  caches directly through `fem.tdcs`; electrode placement is unavailable in
  that path.
- TI combination first removes all electrode volumes from both component
  meshes and requires byte-identical biological head-volume geometry. The
  matched pair-1 ROI is then explicitly mapped onto the augmented component
  support and geometry-checked.
- The three outcomes are TI in the established target ROI, pair-1 E magnitude
  in that exact ROI, and pair-1 E magnitude in the 100 mm3 GM-only ROI under
  F8/Fp2.

## Main campaign gates

Build the schema-v2 operational profile from the verified 30-file staging
manifest. This avoids manually entering subject paths or hashes. The profile
contains the canonical `StudyConfigV2`, new and mutually isolated output/cache
roots, confirmed montage presets, and all source identities. Profile creation
checks the 10 T1 images, 10 T2 images, 10 corrected segmentations, 10 atlases,
and `targets.csv` directly and refuses symbolic links.

```bash
python -m ti_current_repair.repeatability_v2 prepare-campaign \
  --staged-input-root /absolute/path/corrected_v46_input_v1 \
  --atlas-root /absolute/path/atlases \
  --targets-csv /absolute/path/targets.csv \
  --output-root /absolute/new/path/repeatability-v46-native-v1 \
  --cache-root /absolute/new/path/repeatability-v46-fixed-cache-v1 \
  --historical-read-only-root /absolute/path/historical-combined-dataset \
  --simnibs-module SimNIBS/4.6.0-foss-2025b \
  --profile-output /absolute/path/campaign/operational_profile.json
```

With the exact module loaded, generate runtime evidence. The required storage
value is an explicit, audited byte count rather than an implicit default.

```bash
python -m ti_current_repair.repeatability_v2 probe-runtime \
  --profile /absolute/path/campaign/operational_profile.json \
  --evidence-output /absolute/path/campaign/runtime_evidence.json \
  --required-storage-bytes AUDITED_INTEGER_BYTES
```

```bash
export V2_PROFILE=/absolute/path/repeatability-v2-profile.json
export V2_EVIDENCE=/absolute/path/preflight-evidence.json
export V2_OUTPUT_ROOT=/absolute/new/path/repeatability-v2-production
export SIMNIBS_MODULE=SimNIBS/4.6.0-foss-2025b
export EXPECTED_SIMNIBS_VERSION=4.6.0

ti_current_repair/repeatability_v2/hpc/submit.sh preflight
```

The campaign deliberately has no separate four-simulation local-versus-HPC
pilot. `submit.sh run` requires the exact confirmation token
`V2_RUN_CONFIRMATION=submit-full-1600`, reruns the read-only production
preflight, and refuses an existing submission receipt. It submits only the
first QOS-safe wave and one dependent controller. Each controller validates
the completed artifacts before releasing the next wave. The unchanged full
scope is 10 subject scaffolds, 800 remesh simulations, remesh extraction, 20
fixed-cache preparations, 800 fixed simulations, final extraction, 1,600
derived-QC tasks, and one final validator. The two QC waves retain the original
worker indices 0--799 and 800--1599. No wave registers more than 821 task slots
plus its controller, below Stanage's 1,000 submitted-job QOS limit, while all
arrays retain `%50` concurrency.

Every accepted Slurm job is appended immediately to
`V2_SUBMISSION_RECEIPT`. A later submission failure therefore does not erase
earlier job IDs. The controller refuses duplicate stage keys and does not
release downstream work when artifacts are missing or invalid. Failed
scaffold and simulation attempts remain in append-only
`attempts/attempt_NNN` directories; only a complete attempt is referenced by
the stable manifest. Preflight itself creates no output or cache root and
submits no job. Every submission, controller and worker independently verifies
the exact module and imported SimNIBS version.

Schema-2 scaffold receipts are intentionally not reusable because their EEG
caps were generated before corrected-label installation. Recovery preserves
the old receipt while constructing a new append-only attempt, and atomically
promotes a schema-3 receipt only after the installed label, all configured
montage electrodes, temporary mesh QC, cap hash and temporary-mesh deletion
have validated. The approved source corrected map is never resampled or
modified. A remesh task is resumable only when its recorded scaffold-manifest
hash matches the current schema-3 receipt; older outputs remain preserved in
their attempt directories but are superseded by a new append-only attempt.

### Recover the initial wave after a false-complete worker

The December 2026 first wave was reported by Slurm as complete, but fail-closed
artifact validation found a missing subject scaffold. The original worker did
not propagate a rejected `scontrol requeue`, so `COMPLETED 0:0` is insufficient
evidence for those 810 tasks. Preserve the original receipt and failed logs.

`recover-initial-wave` delegates to the existing full `initial-submit` path
using a new receipt. It resubmits the 10 scaffold, 400 left-remesh and 400
right-remesh task indices. Existing task functions verify and reuse valid
manifests. Tasks with no stable manifest and a clean task root create new
append-only attempts; corrupt manifests or unexpected task-root entries stop
for inspection instead of being overwritten. The worker
now exits nonzero if Slurm rejects a requeue, so a dependent controller cannot
treat a missing artifact as successful.

```bash
export V2_PROFILE=/absolute/path/campaign/operational_profile.json
export V2_PREVIOUS_SUBMISSION_RECEIPT=/absolute/path/campaign/submitted_job_ids.tsv
export V2_SUBMISSION_RECEIPT=/absolute/path/campaign/submitted_job_ids.recovery_001.tsv
export V2_LOG_ROOT=/absolute/path/campaign/logs
export V2_RECOVERY_CONFIRMATION=recover-full-initial-wave-810
export SIMNIBS_MODULE=SimNIBS/4.6.0-foss-2025b
export EXPECTED_SIMNIBS_VERSION=4.6.0
bash ti_current_repair/repeatability_v2/hpc/submit.sh recover-initial-wave
```

The new receipt must not already exist and must differ from the immutable
previous receipt. The submitted scientific scope is not reduced. Once the
recovered initial wave validates, its dependent controller releases the next
QOS-safe wave normally.

For later interruptions where the recorded worker artifacts are valid but a
controller was never attached, `resume` remains narrower than `run`: it uses an
explicitly named existing receipt, submits only missing stage keys, and restores
that wave's controller. Recovery controllers for aged-out completed jobs omit
stale dependencies but still validate every artifact before releasing work.

Controllers receive the absolute pipeline directory plus worker and controller
script paths through their Slurm environment; they never derive repository
paths from `BASH_SOURCE`, because Slurm executes a spooled script copy. If a
recorded controller fails before releasing its successor, preserve its receipt
row and append an explicitly bound retry:

```bash
export V2_COMPLETED_WAVE=initial_remesh
export V2_FAILED_CONTROLLER_JOB_ID=12345678
bash ti_current_repair/repeatability_v2/hpc/submit.sh retry-controller
```

The failed job ID must match the latest controller recorded for that wave. The
retry receives a distinct `controller_retry_NNN_after_*` receipt key and runs
the same fail-closed artifact validation before releasing downstream work.

The final validator requires all 1,600 task manifests, 4,800 native outcome
rows, 3,200 geometry rows, 20 fixed caches, 10 subject scaffolds, and 1,600 QC
receipts. It verifies
the exact participant/target/condition/repeat matrix, SimNIBS version, source
provenance, output size records, and fixed-geometry invariance, then writes
consolidated native-metric and geometry tables. Large mesh hashes already
recorded by each task are format-checked but are not recomputed in this final
I/O-conscious pass.

The archived `release-gate` command remains available only for validating old
pilot receipts; the production submitter no longer invokes it.

## Post-campaign entry points

- `v3_audit.audit_v3_fixed_geometry` makes the retain/full-800-replacement
  decision, `probe_existing_mesh_solver` fails closed on the v3 API, and
  `run_v3_fixed_replacement_task` executes the resulting 800-task array through
  the signature-aware `SimNIBS326Adapter` without electrode placement.
- `segmentation_propagation.run_charm45_propagation` executes the isolated
  five-map, ten-simulation CHARM 4.5 propagation with concrete correction,
  meshing, and simulation callbacks.
- `repeatability_combined_analysis_v2.workflow.run_final_analysis` enforces the
  exact 9,600-row native matrix and writes participant-level outputs.
- `repeatability_figure_review.v2_figures.render_v2_figure_package` writes the
  matched-target, under-anode, grayscale, source-table, and pipeline artifacts.
- `packaging.build_checksummed_package` and
  `packaging.verify_checksummed_package` create and independently validate an
  immutable handoff package.
- `retirement.build_retirement_candidate_manifest` inventories candidates;
  even dual approval only makes them eligible for a separately reviewed manual
  workflow. This implementation contains no delete operation.

