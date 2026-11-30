# Uncorrected CHARM Mesh Propagation Design

## Scientific scope

This workflow propagates the ten validated, uncorrected CHARM 4.0.1 tissue
segmentations through one mesh and one complete TIS simulation for each of the
two paper targets. It is a paired segmentation/meshing sensitivity analysis:
each new subject-target result is compared with that participant's distribution
of 40 corrected, fixed-segmentation CHARM remesh results.

It is not the independent-segmentation repeatability experiment. The ten new
meshes belong to ten different participants, so dispersion across them must not
be described as an uncorrected repeatability coefficient of variation or used
as a segmentation variance estimate.

## Fixed and varying stages

- Varies: uncorrected versus corrected tissue labels and the mesh generated
  from those labels.
- Fixed: participant, structural-MRI space, montage, currents, electrode
  geometry, conductivity policy, anatomical atlas, ROI construction, native
  extraction method, and field outcome.
- Each uncorrected mesh is simulated once per target: 20 complete TIS results
  and 40 component solves. The mesh campaign is read-only during simulation.
- The existing corrected reference is the SimNIBS 4.0.1 `remesh` condition,
  40 runs per participant and target.

The EEG-cap coordinates are supplied explicitly from the matching participant's
validated CHARM scaffold. This holds electrode coordinates constant across the
paired comparison. Their paths and hashes are recorded; they are never inferred
from an incomplete new `m2m` directory.

## Architecture

Add a configuration-driven propagation layer to `repeatability_v2`. It joins
the validated CHARM mesh task manifest to explicit participant inputs, creates
20 subject-target tasks, runs the existing native-mesh component solver and TI
combiner, reuses the existing three-outcome native extraction, collects the
results, and performs participant-level paired descriptive analysis against the
historical CHARM remesh tables.

The existing remesh/fixed-mesh launchers and their defaults remain unchanged.
New behavior is opt-in through a strict JSON file. Preflight fails closed on
scope, version, hashes, duplicate subjects, missing files, output/source
overlap, montage definitions, atlas support, or a non-complete mesh campaign.
Submission is dry-run by default and includes an explicit single-task pilot
mode before the 20-task array.

## Reused interfaces

- `charm_mesh_campaign.tasks.read_task_manifest` for the ten validated meshes.
- `stimulation_config.resolve_confirmed_stimulation` for `targets.csv`-bound
  montage and current definitions.
- `SimNIBS46RemeshAdapter` electrode placement, component solve, conductivity
  export and TI combination, generalized to an explicit 4.x runtime version and
  conductivity overrides with configuration-owned runtime-name aliases.
- `native_pipeline.extract_task_manifest` and native `.msh` float64 ROI metrics.
- `historical.validate_collection_receipt` and the collected SimNIBS 4.0.1
  remesh tables as the corrected reference.

## Outputs

The workflow owns a new output root containing configuration and input hashes,
a normalized 20-task manifest, one immutable task directory per subject-target,
three collected native metric tables, a geometry audit, paired subject-level
contrasts, target/outcome summaries with participant-bootstrap intervals, and
machine-readable receipts. Original segmentations, new source meshes, and the
historical corrected dataset remain read-only.

## Statistical outputs

For every subject, target, and outcome, report the single uncorrected estimate,
the corrected-remesh mean, median, sample standard deviation, coefficient of
variation, range, the absolute and percentage paired difference from the
corrected mean, the empirical position within the 40 corrected runs, and whether
the new value lies outside their range.

Across participants, summarize paired differences separately for each target
and outcome. The participant is the inferential/resampling unit. Bootstrap
confidence intervals resample the ten paired participants, never the 40
technical remesh repeats as independent subjects. Results remain explicitly
labelled exploratory SimNIBS 4.0.1 findings.
