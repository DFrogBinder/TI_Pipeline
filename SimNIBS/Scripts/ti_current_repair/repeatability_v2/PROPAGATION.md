# Uncorrected CHARM 4.0.1 propagation campaign

This is the downstream arm for the ten validated meshes in
`canonical_10_uncorrected_meshes_v1`. It runs one complete TIS calculation for
each participant and target: 20 TIS results and 40 component solves. It then
extracts the same three native-mesh outcomes as the historical repeatability
analysis and compares each result with the same participant's 40 corrected
CHARM remesh runs.

This is a paired uncorrected-versus-corrected segmentation/mesh sensitivity
analysis. It is not independent-segmentation repeatability: the ten meshes are
from ten different participants, not ten segmentation realisations of one MRI.

## Configuration

The example production configuration is
`configs/uncorrected_v401_propagation.example.json`. It explicitly records:

- the exact ten-subject allowlist and both targets;
- completed mesh-campaign manifest and preflight paths;
- participant atlas and EEG-cap path templates;
- historical corrected-remesh collection root;
- SimNIBS version, module and Python executable;
- tissue and electrode conductivities, plus explicit version-aware runtime-name
  aliases (for example, `Skull`/`Bone` and `Eye`/`Eye_balls`);
- Slurm resources and concurrency;
- paired-analysis metric, corrected repeat count and bootstrap settings.

The EEG cap comes from the matching participant's existing CHARM scaffold. This
holds electrode coordinates constant in the paired comparison. The simulation
does not reconstruct a head model and does not modify or copy the source mesh.

## Preflight and pilot on Stanage

All HPC commands are user-operated. From the repository `Scripts` directory:

```bash
module purge
module use "$HOME/modules"
module load SimNIBS/4.0.1-foss-2023a
export PYTHONNOUSERSITE=1

CONFIG=ti_current_repair/repeatability_v2/configs/uncorrected_v401_propagation.example.json

python -m ti_current_repair.repeatability_v2.propagation_cli describe \
  --config "$CONFIG"

python -m ti_current_repair.repeatability_v2.propagation_cli preflight \
  --config "$CONFIG"

python -m ti_current_repair.repeatability_v2.propagation_cli submit \
  --config "$CONFIG" --mode pilot
```

The final command is a dry run. Confirm that it reports one simulation and one
extraction array element before explicitly submitting:

```bash
python -m ti_current_repair.repeatability_v2.propagation_cli submit \
  --config "$CONFIG" --mode pilot --submit
```

After both pilot jobs finish, validate the native outputs and extraction receipt:

```bash
python -m ti_current_repair.repeatability_v2.propagation_cli validate \
  --config "$CONFIG" --pilot
```

Do not submit the full graph unless this returns `"status": "complete"`.

## Full graph

First inspect the dry run. It must show simulation and extraction arrays
`0-19%10`, followed by one dependent collection/analysis job:

```bash
python -m ti_current_repair.repeatability_v2.propagation_cli submit \
  --config "$CONFIG" --mode full
```

Then submit explicitly:

```bash
python -m ti_current_repair.repeatability_v2.propagation_cli submit \
  --config "$CONFIG" --mode full --submit
```

The pilot's first task is safely resumed after its input and output hashes are
revalidated. A failed simulation attempt is retained under the task's numbered
`attempts/` directory; rerunning that task starts a new numbered attempt and
never overwrites the failed artifacts. When all dependent jobs have finished:

```bash
python -m ti_current_repair.repeatability_v2.propagation_cli validate \
  --config "$CONFIG"
```

## Scientific outputs

- `collected/<target>/uncorrected_segmentation_mesh/`: one native metric row
  per participant for each of the three outcomes.
- `collected/geometry_audit.csv`: pair-specific electrode-geometry provenance.
- `analysis/paired_subject_contrasts.csv`: the uncorrected estimate and the
  corrected-remesh mean, median, SD, CV, range, paired difference, percentage
  difference and empirical range position for every participant cell.
- `analysis/target_outcome_summary.csv`: participant-level summaries and
  participant-bootstrap confidence intervals.
- JSON receipts bind all stages to configuration, source and output hashes.

Each simulation manifest also records the configured conductivity values, the
accepted runtime-name aliases, and the exact names matched by the loaded
SimNIBS version. The task fails before solving if any required configured
conductivity cannot be matched.

The primary manuscript outcome remains `ti_target` with
`roi_median_v_per_m`. Component-field outcomes are secondary diagnostics. The
analysis never treats the 40 corrected technical repeats as 40 participants and
does not estimate a pure segmentation variance by variance subtraction.
