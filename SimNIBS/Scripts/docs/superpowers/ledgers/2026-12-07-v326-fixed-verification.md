# SimNIBS 3.2.6 Exact Fixed-Geometry Verification

**Date:** 7 December 2026
**Status:** local implementation verified; HPC preflight not yet run; no HPC job submitted
**Branch:** `fix/simnibs326-fixed-geometry-v2`
**Base:** `f4437e5a5dc2bf1d7f10f52089c9d35506fe163c`
**Verified implementation:** `895e4b64562ce278031ee9a8426e0cbef95e3bd5`

## Decision and scope

The replacement arm is ready for user review and a user-operated real-module
preflight. It uses the harmonised corrected-label SimNIBS 3.2.6 remesh branch,
not the native-headreco segmentation repeats. The historical native-float64
tables remain a selection-only preliminary index.

The full proposed production scope is fixed and unreduced:

- 10 participants, two targets and 40 repetitions;
- 20 cache tasks producing 40 immutable pair-specific electrode meshes;
- 800 fixed-geometry simulations and 1,600 component FEM solves;
- 800 fresh native extraction tasks and one final validator;
- no segmentation, head remeshing or electrode placement.

One source remesh repeat is selected independently for each participant-target
cell by nearest native target-ROI spatial median, with the lower repeat breaking
a tie. Its two existing electrode-augmented component meshes are stripped of
fields, hash-bound and reused for all 40 direct-solver repetitions in that cell.

## Implemented safeguards

- The operational profile binds the completed consolidated dataset receipt,
  historical collection receipt and tables, 800 TI meshes, 1,600 component
  meshes, 800 source manifests and ten extraction atlases by SHA-256.
- Production roots must be new, mutually isolated, absolute and disjoint from
  every read-only input.
- The real SimNIBS 3.2.6 probe checks `TDCSLIST.cond2elmdata`, existing-mesh
  `fem.tdcs`, `calc_fields`, mesh I/O, native float64 round-trip behaviour,
  electrode surface tags and the maximum-envelope fixture without running FEM.
- Cache preparation derives currents, conductivities and electrode tags from
  the selected source mesh and manifest. It does not infer them from filenames.
- Fixed workers expose geometry hash, direct existing-mesh FEM and TI
  combination only. Final validation requires zero electrode-placement events.
- Normal workers fail closed on invalid stable artifacts. An audited sparse
  recovery alone receives the replacement flag; invalid caches move to
  `_superseded`, and an invalid stable task manifest is copied into its new
  attempt before replacement.
- Recovery uses exact audited task indices, append-only receipt keys and
  append-mode logs. It can attach a missing recovery controller or dependent
  final validator without submitting the accepted sparse array again.
- Each failed array element has one bounded exact-element requeue. The fixed
  array retains 8 CPUs, 32 GB, 8 hours and `%50` concurrency.

## Local verification evidence

Environment:

```text
Python 3.12.13
pytest 7.4.4
ruff 0.13.0
Linux 6.8.0-155-generic x86_64 GNU/Linux
```

| Check | Result |
|---|---|
| `pytest -q ti_current_repair/repeatability_v2/tests` | 206 passed in 6.03 s |
| `pytest -q simnibs_326_repeatability/tests` | 31 passed in 0.31 s |
| Protected v4 tests: `test_hpc.py`, `test_production_controller.py`, `test_cli_profile.py`, `test_campaign_validation.py` | 51 passed in 0.61 s |
| Ruff on every changed Python file | Passed |
| `py_compile` on every changed production Python module | Passed |
| `bash -n` on v3 submitter, worker and controller | Passed |
| `git diff --check` | Passed |

A repository-wide Ruff invocation also reports one unrelated pre-existing
unused `json` import in `tests/test_packaging_retirement.py`. That file is not
changed by this branch; changed-file lint is clean.

The shared Slurm/controller changes retain the SimNIBS 4.6 defaults. The
protected regression tests confirm the existing `V2` environment, 4.6 module,
job names, resources, waves and controller commands remain unchanged. No 4.6
root, cohort, source provenance, output layout or validation threshold was
changed.

## Proposed new roots

These names are proposals and must still be shown to be absent on HPC:

```text
/mnt/parscratch/users/cop23bi/final_132_repeatability_simnibs326_fixed_config_v2
/mnt/parscratch/users/cop23bi/final_132_repeatability_simnibs326_fixed_cache_v2
/mnt/parscratch/users/cop23bi/final_132_repeatability_simnibs326_fixed_native_v2
/mnt/parscratch/users/cop23bi/final_132_repeatability_simnibs326_fixed_campaign_v2
/mnt/parscratch/users/cop23bi/final_132_repeatability_simnibs326_fixed_logs_v2
```

## Remaining gates and risks

1. Commit `895e4b6` has not been deployed or tested under the real Sheffield
   SimNIBS 3.2.6 module.
2. The proposed historical collection receipt path and all bound source hashes
   still require user-operated HPC verification.
3. The four production roots and config root have not been checked for absence,
   and required storage has not been measured on HPC.
4. The hard-coded scientific expectation of stimulation surface tags 2101 and
   2102 must pass the real-module/source-mesh probe; failure is a refusal, not
   permission to change tags or reconstruct electrodes.
5. The most recent supplied 4.6 evidence predates this ledger: 1,600 native
   metric sets existed, only 800 of 1,600 QC receipts existed, final validation
   was absent, and recovery controller job `12525649` was pending. Its current
   state is unverified and independent of this local v3 implementation.

## User-operated profile, probe and preflight only

The following is intentionally limited to source checks, profile creation, the
non-FEM runtime probe and preflight. It contains no production submission
action. Do not run it until the reviewed implementation commit is deployed.

```bash
rep_repo=/users/cop23bi/Repos/TI_Pipeline/SimNIBS/Scripts
rep_implementation_commit=895e4b64562ce278031ee9a8426e0cbef95e3bd5
rep_dataset=/mnt/parscratch/users/cop23bi/final_132_repeatability_combined_dataset_v1
rep_historical=/mnt/parscratch/users/cop23bi/final_132_repeatability_historical_component_analysis_v1
rep_selection="$rep_historical/collected/simnibs326/collection_receipt.json"
rep_atlases=/mnt/parscratch/users/cop23bi/ZIPs/atlases
rep_config=/mnt/parscratch/users/cop23bi/final_132_repeatability_simnibs326_fixed_config_v2
rep_profile="$rep_config/operational_profile.json"
rep_evidence="$rep_config/runtime_evidence.json"
rep_cache=/mnt/parscratch/users/cop23bi/final_132_repeatability_simnibs326_fixed_cache_v2
rep_output=/mnt/parscratch/users/cop23bi/final_132_repeatability_simnibs326_fixed_native_v2
rep_campaign=/mnt/parscratch/users/cop23bi/final_132_repeatability_simnibs326_fixed_campaign_v2
rep_logs=/mnt/parscratch/users/cop23bi/final_132_repeatability_simnibs326_fixed_logs_v2
rep_preflight_ready=0

cd "$rep_repo"
rep_observed_commit=$(git rev-parse HEAD)
if ! git merge-base --is-ancestor "$rep_implementation_commit" "$rep_observed_commit"; then
    printf 'REFUSAL: implementation commit %s is not an ancestor of %s\n' "$rep_implementation_commit" "$rep_observed_commit"
elif ! git diff --quiet "$rep_implementation_commit".."$rep_observed_commit" -- ti_current_repair/repeatability_v2 simnibs_326_repeatability; then
    printf 'REFUSAL: runtime code differs after reviewed implementation %s\n' "$rep_implementation_commit"
elif [ ! -f "$rep_dataset/_consolidation/complete.json" ] || [ -L "$rep_dataset/_consolidation/complete.json" ]; then
    printf 'REFUSAL: consolidated dataset receipt missing or unsafe\n'
elif [ ! -f "$rep_selection" ] || [ -L "$rep_selection" ]; then
    printf 'REFUSAL: historical v3 collection receipt missing or unsafe: %s\n' "$rep_selection"
else
    rep_root_conflict=0
    for rep_root in "$rep_config" "$rep_cache" "$rep_output" "$rep_campaign" "$rep_logs"; do
        if [ -e "$rep_root" ] || [ -L "$rep_root" ]; then
            printf 'REFUSAL: proposed root already exists: %s\n' "$rep_root"
            rep_root_conflict=1
        fi
    done
    if [ "$rep_root_conflict" -eq 0 ]; then
        rep_source_count=$(find "$rep_dataset/data/simnibs326" -type f -path '*/remesh/repeats/*' \( -name '*_TDCS_1_scalar.msh' -o -name '*_TDCS_2_scalar.msh' -o -name 'TI.msh' \) -printf '%p\n' | wc -l)
        rep_source_bytes=$(find "$rep_dataset/data/simnibs326" -type f -path '*/remesh/repeats/*' \( -name '*_TDCS_1_scalar.msh' -o -name '*_TDCS_2_scalar.msh' -o -name 'TI.msh' \) -printf '%s\n' | awk '{total += $1} END {printf "%.0f", total}')
        if [ "$rep_source_count" -ne 2400 ] || [ -z "$rep_source_bytes" ] || [ "$rep_source_bytes" -le 0 ]; then
            printf 'REFUSAL: expected 2400 source meshes; observed %s\n' "$rep_source_count"
        else
            rep_required_bytes=$(( (rep_source_bytes * 5 + 3) / 4 ))
            sha256sum "$rep_dataset/_consolidation/complete.json" "$rep_selection"
            printf 'ACCEPTED_RUNTIME_CODE_HEAD=%s IMPLEMENTATION_ANCESTOR=%s\n' "$rep_observed_commit" "$rep_implementation_commit"
            printf 'SOURCE_MESHES=%s SOURCE_BYTES=%s REQUIRED_BYTES_WITH_25_PERCENT_MARGIN=%s\n' "$rep_source_count" "$rep_source_bytes" "$rep_required_bytes"
            rep_preflight_ready=1
        fi
    fi
fi
```

Only after that block reports no refusal, use its audited
`rep_required_bytes` value in the same shell:

```bash
if [ "${rep_preflight_ready:-0}" -ne 1 ]; then
    printf 'REFUSAL: source/root audit did not establish readiness\n'
else
    module purge
    module use "$HOME/modules"
    module load SimNIBS/3.2.6-foss-2023a
    export PIPELINE_DIR="$rep_repo"
    source "$rep_repo/simnibs_326_repeatability/hpc/activate_compat.sh"
    export PYTHONNOUSERSITE=1

    python -m ti_current_repair.repeatability_v2 v3-fixed prepare-profile \
      --dataset-root "$rep_dataset" \
      --selection-receipt "$rep_selection" \
      --atlas-root "$rep_atlases" \
      --cache-root "$rep_cache" \
      --output-root "$rep_output" \
      --campaign-root "$rep_campaign" \
      --log-root "$rep_logs" \
      --profile-output "$rep_profile"

    export V3_FIXED_PROFILE="$rep_profile"
    export V3_FIXED_EVIDENCE="$rep_evidence"
    export V3_FIXED_REQUIRED_STORAGE_BYTES="$rep_required_bytes"
    export V3_FIXED_LOG_ROOT="$rep_logs"
    export V3_FIXED_CAMPAIGN_ROOT="$rep_campaign"

    bash ti_current_repair/repeatability_v2/v3_fixed_hpc/submit.sh probe-runtime
    bash ti_current_repair/repeatability_v2/v3_fixed_hpc/submit.sh preflight
fi
```

Expected preflight scope is 10 participants, two targets, 40 repeats, 20 cache
tasks, 800 fixed simulations, 1,600 component solves, array `0-799%50`,
`reduced_scope=false` and `electrode_placement_invoked=false`. Review that
output and the generated profile/evidence hashes before any later submission
decision.
