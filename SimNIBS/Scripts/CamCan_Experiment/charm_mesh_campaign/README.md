# Configuration-driven CHARM meshing

This workflow creates exactly one mesh per validated CHARM
tissue-label map. It does not run segmentation, cortical reconstruction,
surfaces, FEM simulation, or electric-field extraction. The original label
files are read-only and are checked against their recorded SHA-256 hashes
before and after meshing.

The current backend is the existing direct CHARM `create_mesh` implementation.
The campaign config makes the input manifest, output layout, software version,
module, Python executable, CHARM settings policy, quality rules and Slurm
resources explicit. Existing `charm_segmentation_batch` commands remain valid.

## Configuration contract

The JSON schema is intentionally strict. Unknown fields, unsupported backends
or software versions, unsafe output templates, mixed segmentation/meshing
versions, and ambiguous settings are rejected. `realization_id` is part of the
task identity, so ten independent segmentations of one participant produce ten
tasks and ten distinct output paths—not 100 meshes.

`input.required_subject_ids` is an optional, ordered, fail-closed subject
allowlist. When it is present, only those subjects can become tasks; every
listed subject must occur in the source inventory, and duplicated task
identities are rejected. The field is included in the configuration hash.

When an inventory has only one segmentation per participant, set the
`realization_id` column to `null`; the normalized identity is then `seg_001`.
For repeated segmentations, point it at the inventory column containing stable
realization IDs such as `seg_001` through `seg_010`.

## Preliminary uncorrected SimNIBS 4.0.1 repeatability campaign

`configs/uncorrected_v401.example.json` is locked to exactly 10 mesh tasks:
one original, uncorrected CHARM 4.0.1 segmentation and one new mesh for each
member of the canonical repeatability cohort defined by
`ti_current_repair/repeatability_v2/config.py`. It is not a population-meshing
campaign and cannot expand to every row in the source inventory.

The configured source is the live-audited 652-row cleanup preflight manifest
because that inventory records the original uncorrected `source_map`,
`source_sha256`, and `source_bytes` before correction. The explicit
`required_subject_ids` allowlist selects only the canonical ten. The workflow
never reads the corrected-map column or corrected NIfTI files. Preflight fails
if any canonical subject is absent, duplicated, invalid, or does not match its
recorded hash and byte count.

Outputs use the new isolated root
`/mnt/parscratch/users/cop23bi/end_to_end_repeatability/v4.0.1/canonical_10_uncorrected_meshes_v1`.
Nothing under the cancelled, out-of-scope population root
`/mnt/parscratch/users/cop23bi/charm_segmentation_uncorrected_meshes_v1` is
read, reused, overwritten, or deleted by this campaign.

Run these commands from this directory on Stanage after pulling the branch:

```bash
cd /users/cop23bi/Repos/TI_Pipeline/SimNIBS/Scripts/CamCan_Experiment/charm_mesh_campaign
export PYTHONPATH=..

python -m charm_mesh_campaign.cli describe --config configs/uncorrected_v401.example.json
python -m charm_mesh_campaign.cli preflight --config configs/uncorrected_v401.example.json
python -m charm_mesh_campaign.cli submit --config configs/uncorrected_v401.example.json
```

The third command is a dry run: it prints the complete `sbatch` command but
does not submit anything. A valid preflight must report `tasks: 10`,
`ready: 10`, `blocked: 0`, `selected_subjects: 10`, and `status: ready`; the dry
run must report `array_elements: 10` and `--array=0-9%10`. Inspect the preflight
JSON and all ten task-manifest rows first.
Only the following explicit command submits the full validated scope:

```bash
python -m charm_mesh_campaign.cli submit --config configs/uncorrected_v401.example.json --submit
```

After the user-operated array has finished:

```bash
python -m charm_mesh_campaign.cli validate --config configs/uncorrected_v401.example.json
```

Use `--skip-hashes` only for a quick status check; the final campaign receipt
should use the full hash validation. A changed configuration, settings file,
source label, result marker or mesh invalidates reuse. With the example's
`overwrite: false`, stale outputs cause a task to stop rather than being
silently replaced.

## Adapting another campaign

Copy the example config to a new versioned file and change the manifest,
column mapping, output root, expected full task count, SimNIBS contract and
resources. Keep corrected, uncorrected, v4.0.1 and v4.6 products in separate
output roots. A new SimNIBS version is usable only after it is included in the
supported-version registry and its adapter tests pass; changing a module string
alone does not establish methodological compatibility.

The machine-readable outputs are:

- `campaign/task_manifest.tsv`: normalized one-row-per-segmentation work list;
- `campaign/preflight.json`: full-scope readiness and configuration hash;
- `results/<task_key>.json`: input, settings, software, mesh and QC provenance;
- `campaign/submission_receipt.json`: written only after explicit submission.
