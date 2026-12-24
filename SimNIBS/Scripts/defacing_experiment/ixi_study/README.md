# IXI defacing study

The [approved plan](IMPLEMENTATION_PLAN.md) defines a paired study of original and straightened head positions. The workflow takes an approved list of 20 participants. It excludes IXI025. Use a separate data directory for each study.

## Scope and implementation

| Stage | Full study | Implementation |
| --- | ---: | --- |
| Local preparation | 20 intact pairs, 20 atlases, 240 image pairs | One T2w registration, one rigid head transform, one BET mask and one native FreeSurfer atlas per participant |
| CHARM | 240 runs | SimNIBS 4.6.0 with `--skipregisterT2`. Each temporary head mesh supplies the EEG cap for that condition |
| Remeshing | 2,400 meshes | Direct calls to `create_mesh_from_label` with the original CHARM label map and settings. The mesher receives a `sub-` prefix for staging |
| TIS | 4,800 results and 9,600 component solves | `run_existing_head_task` and `SimNIBS46RemeshAdapter` use the same head mesh for both targets. The adapter checks brain geometry before combining fields |
| Analysis | 480 condition means | The native field reader and volume-weighted ROI implementation operate on float64 tetrahedral fields |
| Stanage | 10 arrays, 10 continuation jobs, 1 final validation job | The repeatability controller submits each wave, records IDs and releases its successor after IXI validation |

The candidate defaults are local preparation and analysis, Stanage execution, the entire left hippocampus and left precentral gyrus, and target P95 as the primary endpoint. Confirm these choices before producing study data. The implementation uses native FreeSurfer, BET with `-R -m`, linear MRI interpolation, nearest-neighbour masks and 10 voxels of QuickShear clearance.

## Local setup

Run from `SimNIBS/Scripts`. The launcher uses `IXI_PYTHON` when set and otherwise uses `python`. Use the SimNIBS 4.6.0 environment with NumPy, SciPy, nibabel and Matplotlib. The package imports the existing code directly from this checkout.

```bash
defacing_experiment/ixi_study/ixi.sh describe
```

The local preparation PATH must resolve the following programs. Set up each environment before preflight. Use the Python entry points installed with each defacer.

- SimNIBS 4.6.0 `register` and the matching Python environment. [SimNIBS registration](https://simnibs.github.io/simnibs/build/html/documentation/command_line/register.html)
- FSL with `FSLDIR` set and the standard reference data installed. Include `fsl`, `flirt`, `bet`, `fslreorient2std` and `fsl_deface`. Install PyDeface with its Nipype dependencies in an environment that can locate FSL. The workflow requests the warped keep mask with `--nocleanup`.
- QuickShear 1.2.0. Install `quickshear==1.2.0` into a Python environment and put its `quickshear` entry point on PATH. [QuickShear](https://pypi.org/project/quickshear/1.2.0/)
- MRI_Deface. Install the standalone `mri_deface` binary and unpack the two GCA files named in the example configuration. [FreeSurfer MRI_Deface](https://freesurfer.net/fswiki/mri_deface)
- AFNI with `afni_refacer2`, `3dAllineate`, its helper programs and the distributed MNI reference and shell datasets. The workflow uses `-mode_deface`. [AFNI refacer](https://afni.nimh.nih.gov/pub/dist/doc/program_help/afni_refacer2.html)
- FreeSurfer with `FREESURFER_HOME`, `recon-all`, `mri_convert` and a valid licence. The existing `make_atlas.sh` runs the native backend on the intact original T1w. [FreeSurfer labels](https://raw.githubusercontent.com/freesurfer/freesurfer/dev/distribution/FreeSurferColorLUT.txt)

Set `IXI_ROOT` to an absolute data directory outside the Scripts tree. Copy `study.example.json` there as `study.json`. Paths in this file are relative to the data root or absolute. The configuration supplies a common upright, full-head T1w reference, a licence, two GCA files and a cohort table. The `cohort.csv` header is `participant,t1w,t2w`. Use one row per approved `IXI` identifier with three digits. The scan paths are relative to the table or absolute. Supply the original intact NIfTI scans in millimetres. Use one unique T1w and T2w per participant.

The example reserves 200 GiB locally and 8,192 GiB on Stanage. These are configurable estimates. Size the storage for the actual meshes, all five native files per simulation, original preparation products, logs and retries. Check the allocation and any user quota separately from the free space reported by the filesystem.

```bash
defacing_experiment/ixi_study/ixi.sh preflight --data-root "$IXI_ROOT"
defacing_experiment/ixi_study/ixi.sh prepare --data-root "$IXI_ROOT"
```

Preflight checks the cohort, geometry, storage, software, confirmed montages and runtime. It emits JSON and exits nonzero on failure. Preparation repeats that check and binds the inputs, settings, code, software versions and executable hashes in `prepared.json`. Each participant has a separate attempt directory and a completion record. A repeat invocation checks and reuses valid records. Failed and interrupted attempts remain available.

## Geometry and review

SimNIBS `register` writes a fixed-to-moving RAS millimetre matrix. The first call uses T1w as fixed and T2w as moving. The second uses the common reference as fixed and the original T1w as moving. The workflow composes the two matrices for straightened T2w sampling. Each position uses a RAS+ lattice padded to contain both source fields of view. The straightened lattice uses the common reference spacing and orientation. Both images are sampled directly from the original scans. The BET mask is derived once from the original T1w and follows the same head transform.

Review `preparation/<participant>/attempts/attempt_NNN/` for each participant. Use the attempt number in `complete.json`.

1. Inspect `t1_t2.png`, `brain.png`, `straightened/reference.png` and the full volumes. Confirm orientation, registration, complete face and scalp coverage, and the brain mask. The corner checks establish geometric coverage of the available source scans.
2. Review every defacer's `tool.nii.gz`, `removal.png`, `removal.nii.gz`, `ambiguous.nii.gz`, `qc.json` and aligned T2w. PyDeface and FSL supply keep masks. Fractional retention is preserved. MRI_Deface, QuickShear and AFNI use the observed transition from nonzero T1w intensity to zero. The workflow checks that the mask reproduces the tool output. Zero-valued T1w voxels next to removal or with nonzero T2w signal are flagged for review because the image alone cannot identify their removal status.
3. Inspect the intact `atlas.nii.gz` against the original T1w and confirm both regions. For each accepted participant enter `approved` in the `decision` column of `review.csv` and the reviewer's name in `reviewer`. Keep the participant and preparation hash columns intact. Unresolved geometry or mask problems require review before launch.

## User-operated Stanage candidate

Transfer the matching checkout and the data root's `study.json`, `prepared.json`, `review.csv` and complete `preparation/` tree. Use the approved storage location for these identifiable MRI products. The preparation receipts use relative paths. The original source files and FreeSurfer licence are needed for local preparation. The transferred analysis reads the completed atlas from the preparation tree.

On Stanage set `IXI_ROOT` to the absolute destination. The launcher loads `SimNIBS/4.6.0-foss-2025b` from the user module path. It checks the Python runtime, CHARM version, conductivity table, settings, preparation receipts and code hashes. The candidate uses the Sheffield partition, up to 50 simultaneous array tasks, 8 cores, 32 GiB and 8 hours per worker. Controllers use 1 core, 8 GiB and 2 hours. The singleton validator uses 1 core, 8 GiB and 8 hours. Confirm resources, filesystem locking and Slurm limits during site review.

```bash
defacing_experiment/ixi_study/stanage.sh preflight "$IXI_ROOT"
```

**Scope for initial submission**

Full IXI study, 20 participants, two left-sided targets. One CHARM array `0-239`, three mesh arrays `0-799`, six simulation arrays `0-799`, one final validator. Expected outputs are 240 maps and caps, 2,400 study meshes and 4,800 TI fields from 9,600 component calculations. Each array uses local indices. The launcher releases the next array after its predecessor passes checksum and provenance checks.

```bash
defacing_experiment/ixi_study/stanage.sh submit "$IXI_ROOT"
```

`status` checks the recorded jobs and the expected task paths, reports missing and invalid results, and verifies completed file hashes. For a full campaign this reads several terabytes. `submitted_job_ids.tsv` records accepted Slurm IDs. Logs and submission intents are kept with the study. A worker failure requests a single requeue. A terminal failure leaves its attempt and diagnostic records for inspection.

```bash
defacing_experiment/ixi_study/stanage.sh status "$IXI_ROOT"
```

**Scope for recovery**

The same full 20-participant study and output counts apply. Recovery checks the queue and terminal accounting for recorded jobs, then validates the existing results. Only missing indices in the earliest incomplete wave are submitted. If that wave is complete, recovery can release the next wave. A lost scheduler reply blocks further submission until the unrecorded job is reconciled. Check the intent, scheduler evidence and receipt before any manual reconciliation. Invalid completed records require investigation.

```bash
defacing_experiment/ixi_study/stanage.sh resume "$IXI_ROOT"
```

## Validation and analysis

Transfer the results and preparation records to the local analysis directory, preserving relative paths. The validator checks all 7,440 task records and their output hashes. Each study mesh must reference the correct CHARM map and each TI result must reference its corresponding shared mesh. Validation writes `validated.json` only after all 4,800 simulations pass. The analysis repeats validation and writes a separate `failures.csv` for missing, interrupted or failed attempts.

```bash
defacing_experiment/ixi_study/ixi.sh validate --data-root "$IXI_ROOT"
defacing_experiment/ixi_study/ixi.sh analyse --data-root "$IXI_ROOT"
```

The analysis prints its output directory. `fields.csv` contains one row per native TI mesh, including source hashes. Mesh centres are mapped to original T1w world space using `to_original.txt` before atlas sampling. Target membership uses grey-matter tetrahedra with centres inside Destrieux labels 17 and 11129. The whole-brain denominator includes white matter, grey matter and CSF. Mean and P95 are volume-weighted. Volumes above 0.2 V/m use a strict threshold. The strongest 5% is defined by brain volume, with proportional allocation at ties. The overlap is reported in mm³ and as fractions of both the target and strongest-field volumes.

`condition_means.csv` averages ten repeats within each participant, target and condition. `individual_changes.csv` reports each method minus intact at the same position, followed by the straightened effect minus the original effect. `group_comparisons.csv` reports participant-level means, two-sided 95% t intervals and Holm-adjusted p-values over the 30 contrasts per endpoint. The intervals are pointwise. `electrodes.csv` gives cap coordinates and displacements in the original frame. `tissues.csv` reports tissue volume changes and Dice overlap against same-position intact segmentation. `mask_overlap.csv` gives removal volume and Dice overlap against the same method in the original position, using the original intact grid.

## Synthetic checks

```bash
python -m pytest -q defacing_experiment/ixi_study/tests
```

These tests use generated scans, synthetic task records and simulated scheduler responses. The Stanage profile remains a candidate pending site preflight and production evidence.
