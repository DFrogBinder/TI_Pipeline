# SimNIBS 4.6 corrected-map scaffold reuse design

## Intent

Restore the proven corrected-v4 scaffold lifecycle for the SimNIBS 4.6
repeatability campaign. The approved SimNIBS 4.0.1 corrected tissue map must
be installed before the temporary mesh that generates subject-space EEG
coordinates. A fresh SimNIBS 4.6 segmentation is bootstrap support only.

## Scope

- Preserve the canonical production scope: 10 subjects, two targets, two
  conditions and 40 repeats, for 1,600 TI simulations and 3,200 component
  solves.
- Preserve the existing controller, Slurm resources, task graph, direct
  `meshmesh` repeat generation, fixed-mesh cache and analysis stages.
- Change only subject-scaffold construction and the validators that consume
  its receipt.
- Do not resample or modify the approved source corrected maps.

## Reuse decision

The proven source is `CamCan_Experiment/cohort_pipeline/workflow.py`:

1. run CHARM registration and segmentation only;
2. record the generated-label hash;
3. replace that label with the exact hash-verified corrected map;
4. run `charm <subject> --mesh` so the temporary mesh and EEG cap use the
   corrected geometry;
5. validate the mesh, cap and installed-label hash;
6. delete the temporary mesh;
7. reuse the installed corrected label and cap for independent direct remeshes.

The v2 implementation will adopt this lifecycle inside its existing scaffold
API. It will not introduce a second pipeline or call the cohort manifest
runner, whose storage contract is incompatible with repeatability v2.

## Receipt and recovery contract

- Scaffold receipts move to schema version 3, invalidating all schema-2
  receipts whose EEG caps were generated before corrected-label installation.
- The receipt records the segmentation-only command, pre-install generated
  label hash, installed corrected-label path/hash, temporary-mesh command and
  hash, removal status, EEG-cap hash, and explicit corrected-label cap
  provenance.
- Existing invalid receipts may remain while a new append-only attempt runs;
  they are replaced atomically only after the new attempt validates.
- The installed corrected label and EEG cap remain inside the successful
  attempt directory. The temporary mesh is removed after validation.
- A failed cap/mesh stage remains an immutable failed attempt. No completed
  scaffold receipt is written.

## Validation

- Exact source T1, T2 and corrected-map hashes remain mandatory.
- No exact comparison against the newly generated SimNIBS 4.6 label grid is
  performed; the generated label is replaced, not treated as authoritative.
- The temporary corrected-label mesh must pass the existing structural QC.
- The EEG cap must be non-empty and contain every electrode used by the two
  configured repeatability montages.
- Campaign validation and the direct-mesh adapter accept schema 3 only.

## Approaches considered

1. Relax the one-voxel equality check. Rejected because it would retain EEG
   caps generated from the uncorrected 4.6 geometry.
2. Resample corrected maps onto the generated 4.6 grid. Rejected because it
   creates a new authoritative segmentation derivative and changes the
   approved-map hash boundary.
3. Restore corrected-map-first scaffold construction. Selected because it is
   the established 4.0.1 lifecycle and preserves the approved maps exactly.
