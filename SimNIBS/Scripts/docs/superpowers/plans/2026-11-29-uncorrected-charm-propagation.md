# Uncorrected CHARM Propagation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a fail-closed, reusable workflow that simulates and analyses the ten validated uncorrected CHARM 4.0.1 meshes without changing the existing repeatability pipelines.

**Architecture:** A strict JSON configuration joins the completed mesh campaign to explicit per-subject atlas and EEG-cap inputs, produces 20 simulation tasks, and calls generalized existing native-mesh simulation and extraction functions. A separate collection and analysis stage performs participant-paired descriptive comparisons against the historical corrected CHARM remesh tables.

**Tech Stack:** Python 3, NumPy, SimNIBS 4.x, native Gmsh `.msh`, JSON/CSV/TSV, pytest, Bash and Slurm.

**Spec:** `docs/superpowers/specs/2026-11-29-uncorrected-charm-propagation-design.md`

## Global Constraints

- The production scope is exactly the canonical ten subjects, two targets, one mesh per subject, 20 complete TIS simulations, and 40 component solves.
- Source segmentations, source meshes, CHARM scaffolds, historical simulations, and historical extraction tables are read-only.
- SimNIBS version, module, Python executable, paths, resource requests, montages, conductivities, targets and analysis settings are configuration values.
- Native `.msh` float64 fields are authoritative; NIfTI is not used for scientific extraction.
- Submission is dry-run by default and a pilot is available before the full array.
- The new condition is a paired segmentation/mesh sensitivity analysis, not independent-segmentation repeatability.
- Existing `repeatability_v2` remesh/fixed behavior and launch defaults must remain backward compatible.

## Review Focus

- A 652-row mesh manifest or wrong subject allowlist must fail before any submission command is produced.
- A mesh result with a stale hash, wrong SimNIBS version, failed QC, or duplicate subject must fail preflight.
- An output path overlapping any source root must fail before directories are created.
- Missing or mismatched atlas/EEG-cap inputs and montage/target mismatches must fail preflight.
- Analysis must reject missing subjects, any corrected cell not containing exactly 40 remesh runs, or attempts to pool participants as technical repeats.

---

### Task 1: Strict configuration and normalized task manifest

**Files:**
- Create: `ti_current_repair/repeatability_v2/propagation_config.py`
- Create: `ti_current_repair/repeatability_v2/propagation_campaign.py`
- Create: `ti_current_repair/repeatability_v2/configs/uncorrected_v401_propagation.example.json`
- Test: `ti_current_repair/repeatability_v2/tests/test_propagation_campaign.py`

**Interfaces:**
- Consumes: the completed mesh-campaign task manifest and result JSON files.
- Produces: `load_propagation_config(path)`, `preflight_propagation(config)`, `read_propagation_tasks(path)`, and a normalized 20-row task manifest.

- [x] Write tests for strict fields, exact ten-subject selection, 20-task ordering, hash/result validation, source/output separation, and failures for the five review-focus input classes owned by preflight.
- [x] Run the focused tests and verify they fail because the new modules do not exist.
- [x] Implement the configuration model and preflight with no output creation except an explicitly requested preflight receipt/task manifest.
- [x] Run the focused tests and verify they pass.

### Task 2: Existing-mesh simulation with full provenance

**Files:**
- Modify: `ti_current_repair/repeatability_v2/simnibs_adapter.py`
- Modify: `ti_current_repair/repeatability_v2/execution.py`
- Modify: `ti_current_repair/repeatability_v2/native_pipeline.py`
- Modify: `ti_current_repair/repeatability_v2/propagation_campaign.py`
- Test: `ti_current_repair/repeatability_v2/tests/test_propagation_campaign.py`
- Test: `ti_current_repair/repeatability_v2/tests/test_execution_cache.py`

**Interfaces:**
- Consumes: one normalized propagation task, `StimulationConfig`, an existing head mesh, an explicit EEG-cap file, and configured conductivities.
- Produces: `run_existing_head_task(...)`, `run_propagation_task(...)`, and a v2-compatible complete task manifest containing mesh/input hashes, component geometry, component fields and TI field.

- [x] Write tests proving no head mesh is rebuilt, the source mesh is not modified, the explicit runtime version and conductivities are recorded, existing valid results resume, and stale/incomplete outputs fail closed.
- [x] Run the tests and verify the new behavior fails before implementation.
- [x] Generalize the existing adapter without changing its 4.6 defaults, implement the existing-head execution primitive, and connect it to the campaign task.
- [x] Generalize native extraction's geometry contract to accept any manifest with explicit component geometry while retaining fixed-cache behavior.
- [x] Run the focused and existing execution/native-extraction suites and verify they pass.

### Task 3: Native extraction, collection and paired analysis

**Files:**
- Create: `ti_current_repair/repeatability_v2/propagation_analysis.py`
- Modify: `ti_current_repair/repeatability_v2/propagation_campaign.py`
- Test: `ti_current_repair/repeatability_v2/tests/test_propagation_analysis.py`

**Interfaces:**
- Consumes: 20 complete propagation manifests and validated historical SimNIBS 4.0.1 collection tables.
- Produces: `extract_propagation_task(...)`, `collect_propagation(...)`, and `analyse_paired_propagation(...)` receipts plus native tables and paired/group summary CSV files.

- [x] Write tests for 60 extracted rows, exact subject-target-outcome joins, 40-run corrected cells, descriptive statistics, empirical range position, participant-level bootstrap reproducibility, and rejection of incomplete cells.
- [x] Run the tests and verify they fail before implementation.
- [x] Reuse native extraction for each complete task, collect three outcomes and geometry, and bind every table to hashes in its receipt.
- [x] Implement paired subject-level contrasts and participant-bootstrap summaries without treating technical repeats as participants.
- [x] Run the focused tests and verify they pass.

### Task 4: CLI, user-operated Slurm graph and documentation

**Files:**
- Create: `ti_current_repair/repeatability_v2/propagation_cli.py`
- Create: `ti_current_repair/repeatability_v2/propagation_hpc/simulate_array.slurm`
- Create: `ti_current_repair/repeatability_v2/propagation_hpc/extract_array.slurm`
- Create: `ti_current_repair/repeatability_v2/propagation_hpc/collect_analyse.slurm`
- Create: `ti_current_repair/repeatability_v2/propagation_hpc/submit.sh`
- Create: `ti_current_repair/repeatability_v2/PROPAGATION.md`
- Test: `ti_current_repair/repeatability_v2/tests/test_propagation_cli_hpc.py`

**Interfaces:**
- Consumes: the strict campaign configuration and stage/task indices.
- Produces: `describe`, `preflight`, `simulate-task`, `extract-task`, `collect`, `analyse`, `validate`, dry-run submission, pilot submission and full dependency graph commands.

- [x] Write CLI and launcher tests for exact scope reporting, dry-run default, array `0-19`, pilot `0`, dependencies, explicit module/resources, and refusal to submit without a ready preflight.
- [x] Run the tests and verify they fail before implementation.
- [x] Implement the CLI, Slurm workers, guarded submitter and copy-paste documentation.
- [x] Run Python syntax checks, `bash -n`, focused tests, and existing mesh-campaign/repeatability-v2 regression tests.

### Task 5: Whole-branch verification and review

**Files:**
- Modify only files identified by review findings.

**Interfaces:**
- Consumes: Tasks 1-4 and their receipts/tests.
- Produces: a reviewed feature branch with no unresolved critical or important findings.

- [x] Run the complete relevant test suite and record counts and environment.
- [x] Run `git diff --check`, Python compilation, shell syntax checks, and inspect the generated example dry-run command.
- [x] Review the entire diff against the spec, plan Review Focus, and backward-compatibility constraints; apply one test-first fix pass if needed.
- [x] Commit the implementation on the isolated feature branch; do not merge, push, or submit HPC jobs without separate authorization.
