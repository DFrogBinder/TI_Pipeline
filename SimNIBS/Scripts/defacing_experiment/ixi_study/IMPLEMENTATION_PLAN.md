# IXI defacing study implementation plan

**Goal**  
Build one workflow that measures how five defacing methods change the simulated E-field, and whether straightening the head before defacing changes those effects.

**Location**  
Keep all new code, tests, configuration, launchers and documentation in `defacing_experiment/ixi_study/`. Save this plan there as `IMPLEMENTATION_PLAN.md` when implementation begins. Import the existing variability and repeatability code directly. Keep study data and results in a separate, configurable data directory.

**Status**  
Plan Mode allows inspection and planning. Implementation will begin once we leave Plan Mode. Subject selection comes later, so the software must be testable with synthetic inputs before the 20 participants are chosen.

## 1. Study design

For each participant, run the same six image conditions twice, once in the original head position and once after rigidly straightening the head.

| Stage | Full study |
|---|---:|
| Participants | 20 |
| Head positions per person | 2 |
| Image conditions per position | 6 — intact, PyDeface, FSL-Deface, MRI_Deface, QuickShear and AFNI |
| CHARM 4.6.0 tissue maps | 240 |
| Head meshes, ten per tissue map | 2,400 |
| TIS simulations, both targets on each mesh | 4,800 |
| Electrical field calculations, two electrode pairs per simulation | 9,600 |

Use one CHARM segmentation per image condition. Share each of its ten head meshes across the left hippocampus and left M1 simulations. Keep `IXI025` outside the cohort. The software will accept the approved participant list later, with no built-in participant IDs.

## 2. Reuse the two existing studies

| Existing code | How the IXI workflow will use it |
|---|---|
| [Variability study meshing function](/home/boyan/sandbox/TI_Pipeline/SimNIBS/Scripts/CamCan_Experiment/charm_segmentation_batch/mesh_collected_segmentations.py:411) | Call `create_mesh_from_label` directly, requiring SimNIBS 4.6.0. It already checks the tissue map, creates and reloads the mesh, and records checksums. |
| [Repeatability study simulation adapter](/home/boyan/sandbox/TI_Pipeline/SimNIBS/Scripts/ti_current_repair/repeatability_v2/simnibs_adapter.py:641) and [existing-head runner](/home/boyan/sandbox/TI_Pipeline/SimNIBS/Scripts/ti_current_repair/repeatability_v2/execution.py:366) | Reuse electrode placement, the two field calculations, TIS combination and output verification. Supply an IXI task record because the existing record only accepts right M1. |
| [Repeatability study launcher](/home/boyan/sandbox/TI_Pipeline/SimNIBS/Scripts/ti_current_repair/repeatability_v2/production_controller.py:768) | Reuse the functions that submit batches, record job IDs, check results and release the next batch. Supply the IXI task list and validation rules. |
| [Confirmed stimulation settings](/home/boyan/sandbox/TI_Pipeline/SimNIBS/Scripts/ti_current_repair/stimulation_config.py:195) and [native field reader](/home/boyan/sandbox/TI_Pipeline/SimNIBS/Scripts/ti_current_repair/repeatability_v2/mesh_io.py:23) | Read the existing montages and currents, then calculate field measurements directly from the full-precision mesh results. |

The full workflows in those studies assume CamCAN data and previously corrected tissue maps. The new IXI code will supply fresh CHARM 4.6 maps and its own task list. The preliminary defacing simulation scripts stay outside this execution path.

## 3. Implementation sequence

- [ ] **Create the study entry point and input checks.** Provide `describe`, `preflight`, `prepare`, `submit`, `status`, `resume`, `validate` and `analyse` commands. `describe` must show the full study without any MRI files. Production preflight requires exactly 20 unique participants, one intact T1w/T2w pair each, verified image geometry, sufficient storage and all required software. Record checksums for inputs, settings and reused code.
- [ ] **Prepare the two head positions.** Register each intact T2w to its T1w once. Estimate one six-degree-of-freedom transform from the intact T1w to a common full-head reference. Use the same transform for all five methods. Resample from the original scans, preserve the full face and scalp, and save the inverse transform for comparing results. Check alignment visually and verify that no anatomy was cropped. [SimNIBS rigid registration](https://simnibs.github.io/simnibs/build/html/documentation/command_line/register.html)
- [ ] **Implement the five defacers.** Run each on T1w at both head positions and apply its removal mask to the aligned T2w. Use the same voxel-axis convention throughout. Save the original tool output, mask, version, settings and quality checks. For QuickShear, use one brain mask derived from the intact scan and transform it with the head. For tools that return only an image, verify the inferred removal mask against the output and flag ambiguous regions for review. [QuickShear](https://pypi.org/project/quickshear/1.2.0/) · [MRI_Deface](https://freesurfer.net/fswiki/mri_deface) · [AFNI](https://afni.nimh.nih.gov/pub/dist/doc/program_help/afni_refacer2.html)
- [ ] **Build the head models.** Run CHARM 4.6.0 once per image pair, using the already-aligned T2w. Retain the resulting tissue map and registration files. Generate the electrode-position file with a temporary CHARM mesh for each condition. Keep those 240 temporary meshes separate from the 2,400 study meshes. Use the variability study’s mesher ten times per tissue map and verify that the map stays identical across all ten.
- [ ] **Run the simulations.** Read the confirmed left hippocampus and left M1 montages from `utils/targets.csv`. Use the same tissue conductivities throughout. For each head mesh, run both targets in separate output directories and verify that both reference the same source mesh. Check that the brain geometry matches between electrode pairs before combining their fields.
- [ ] **Measure and compare the results.** Generate one anatomical atlas per participant from the intact original T1w using the [existing atlas workflow](/home/boyan/sandbox/TI_Pipeline/SimNIBS/Scripts/CamCan_Experiment/atlas/make_atlas.sh:215). Map mesh coordinates back to that reference before measuring the fields. Report target P95 and mean, overlap with the strongest 5% of the brain field, and target and whole-brain volume above 0.2 V/m. Record electrode displacement, tissue changes, mask overlap and failures.

## 4. Launch, recovery and acceptance

**Recommended defaults pending your review:** use Stanage for the full study, with local MRI preparation and analysis. Use the whole left hippocampus and left precentral gyrus as the measurement regions, with P95 as the primary result. These choices were proposed earlier and have yet to be confirmed.

- [ ] **Prepare a user-operated Stanage launcher.** Use the repeatability study’s SimNIBS `4.6.0-foss-2025b` module and one automatic retry. Plan one batch of 240 head reconstructions, three batches of 800 meshes, six batches of 800 target simulations and one final validation job. Release one batch at a time after checking the previous outputs. Treat this IXI configuration as a new candidate until preflight verifies it.
- [ ] **Make recovery safe.** Reuse completed work only when its input and output checksums still match. Preserve failed attempts and identify the affected participant, method, position and stage. Block duplicate submissions and report missing results explicitly.
- [ ] **Verify before using real scans.** Test the full task count, left-M1 selection, shared head meshes, rigid-transform direction, mask transfer, missing tools, corrupted files, interrupted jobs and repeated submissions. Run the existing studies’ relevant regression tests and check the new shell scripts. Use synthetic data and simulated scheduler responses for these tests.
- [ ] **Validate the scientific comparison.** Average the ten repeats within each participant and condition. Compare each method with intact processing at the same head position, then compare those differences between positions. Report individual changes, participant-level 95% confidence intervals and adjustments for multiple comparisons. Keep a separate failure table. A complete run requires all 4,800 validated TIS results.

The local inspection found PyDeface, FSL and SimNIBS 4.6.0. It did not locate standalone QuickShear, MRI_Deface or AFNI executables. The implementation will include dependency checks and setup instructions for those tools. Actual participant selection, data transfer and job submission remain separate from this code build. You’ll operate the Stanage launch and monitoring commands.

