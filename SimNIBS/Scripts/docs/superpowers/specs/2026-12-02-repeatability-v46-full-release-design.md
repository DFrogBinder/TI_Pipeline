# SimNIBS 4.6 full repeatability release design

## Decision

Release the canonical SimNIBS 4.6 repeatability campaign directly on Stanage.
The separate four-simulation local-versus-HPC pilot is not part of this
campaign. Release remains fail-closed on the real staged inputs, exact software
identity, available storage, canonical scope, new output roots, and an explicit
full-scope confirmation token.

## Scope

- 10 canonical participants.
- Left hippocampus and right M1.
- Fixed-segmentation remeshing and fixed-mesh conditions.
- 40 repeats per participant, target, and condition.
- 1,600 complete TI simulations and 3,200 component solves.
- SimNIBS 4.6.0 meshing and simulation using the approved corrected
  segmentation maps generated under SimNIBS 4.0.1. This is an explicit
  mixed-provenance condition, not independent 4.6 segmentation.
- Native float64 mesh fields remain authoritative; NIfTI files are QC only.

This is not independent CHARM segmentation repeatability. The corrected maps
are held fixed and are remeshed under SimNIBS 4.6.0.

## Release controls

1. Build the operational profile from the staged dataset manifest rather than
   hand-entering subject paths or hashes.
2. Verify all 30 staged inputs, all 10 atlases, and `targets.csv` directly.
3. Probe the loaded SimNIBS runtime, CHARM/FEM APIs, native float64 `.msh`
   round-trip, and storage headroom.
4. Require `V2_RUN_CONFIRMATION=submit-full-1600` before any `sbatch` call.
5. Run CHARM exactly once per subject to establish SimNIBS 4.6 registration
   and EEG-cap coordinates; mark its segmentation non-authoritative and create
   one corrected-label `meshmesh` QC mesh.
6. Generate every experimental remesh directly from the approved corrected
   label using `meshmesh`; never rerun segmentation inside a repeat.
7. Submit the staged graph with bounded retries and `afterok` dependencies;
   failed task attempts remain append-only and a retry writes into a new
   attempt directory.
8. Run a final dependent validator that checks the exact task matrix, native
   outputs, extraction tables, fixed-geometry invariance, caches, QC receipts,
   and version/provenance identities.

## Compatibility

The historical pilot receipt validator remains available for archived work,
but the production submitter no longer invokes it. Existing scientific task
implementations and their output layouts are unchanged.
