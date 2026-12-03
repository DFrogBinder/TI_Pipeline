# SimNIBS 4.6 Repeatability QOS-Safe Controller Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace eager full-graph Slurm submission with a resumable, artifact-validated controller chain that preserves the completed first wave and releases the remaining full campaign within Stanage QOS limits.

**Architecture:** Add a focused Python production-controller module and a thin controller Slurm wrapper. Keep the scientific stage plan and worker unchanged; add an operational wave plan with append-only receipts, exact artifact gates, and explicit initial/resume/advance entry points.

**Tech Stack:** Python 3, pytest, Bash, Slurm `sbatch`, existing repeatability-v2 profile/worker/validation code.

**Spec:** `docs/superpowers/specs/2026-12-03-repeatability-v46-qos-controller-design.md`

## Global Constraints

- Full scope remains 10 subjects, 2 targets, 2 conditions, 40 repeats, 1,600 simulations, and 3,200 component solves.
- Use `SimNIBS/4.6.0-foss-2025b`; preserve existing CPUs, memory, walltime, and `%50` concurrency.
- Maximum scheduling-wave array coverage is 800 elements; QC is split into exact non-overlapping ranges 0--799 and 800--1599.
- Existing HPC outputs and the partial three-row TSV receipt are read-only inputs to the resume decision.
- No HPC jobs are submitted locally; submission remains user-operated.

## Review Focus

- A malformed or duplicate legacy receipt must fail before any `sbatch` call.
- A partially accepted multi-job wave must retain accepted job IDs and record the failure.
- QC range splitting must have neither gaps nor overlaps and must keep the original worker task indices.
- A stale or duplicate controller attachment must be refused.
- A zero-exit Slurm job with missing or invalid artifacts must not release downstream work.

---

### Task 1: Operational wave plan and ranged Slurm commands

**Files:**
- Create: `ti_current_repair/repeatability_v2/production_controller.py`
- Modify: `ti_current_repair/repeatability_v2/hpc.py`
- Test: `ti_current_repair/repeatability_v2/tests/test_production_controller.py`

**Interfaces:**
- Consumes: `StageSpec`, `build_production_stage_plan()`, and existing worker stage names.
- Produces: `WaveSpec`, `build_production_wave_plan()`, and ranged `build_sbatch_command(..., array_start, array_end)`.

- [ ] Write failing tests proving exact wave coverage, resources, dependencies, the two QC ranges, and the 800-element ceiling.
- [ ] Run the focused tests and confirm they fail for missing interfaces.
- [ ] Implement the minimal immutable wave plan and ranged command construction.
- [ ] Run focused tests and confirm they pass.
- [ ] Commit.

### Task 2: Append-only receipt and safe submission engine

**Files:**
- Modify: `ti_current_repair/repeatability_v2/production_controller.py`
- Test: `ti_current_repair/repeatability_v2/tests/test_production_controller.py`

**Interfaces:**
- Consumes: `WaveSpec` and ranged command construction.
- Produces: `read_submission_receipt()`, `append_receipt_row()`, `submit_wave()`, and duplicate/failure guards.

- [ ] Write failing tests for the existing three-row receipt, duplicate rows, incremental accepted-job persistence, invalid job IDs, and failure JSON.
- [ ] Run focused tests and confirm expected failures.
- [ ] Implement atomic, append-only receipt handling and injectable command execution.
- [ ] Run focused tests and confirm they pass.
- [ ] Commit.

### Task 3: Stage artifact gates and controller advancement

**Files:**
- Modify: `ti_current_repair/repeatability_v2/campaign_validation.py`
- Modify: `ti_current_repair/repeatability_v2/production_controller.py`
- Test: `ti_current_repair/repeatability_v2/tests/test_production_controller.py`
- Test: `ti_current_repair/repeatability_v2/tests/test_campaign_validation.py`

**Interfaces:**
- Consumes: operational profile, existing scaffold/cache/task/QC validation primitives, receipt state.
- Produces: `validate_stage_outputs(profile, stage_key)` and `advance_controller(...)`.

- [ ] Write failing tests that accept complete stage artifacts, reject missing artifacts, validate the active first wave before continuation, and refuse duplicate advancement.
- [ ] Run focused tests and confirm expected failures.
- [ ] Expose stage-scoped validation by reusing existing fail-closed validators; implement one-wave advancement.
- [ ] Run focused tests and confirm they pass.
- [ ] Commit.

### Task 4: CLI, Slurm controller, and launcher integration

**Files:**
- Modify: `ti_current_repair/repeatability_v2/cli.py`
- Create: `ti_current_repair/repeatability_v2/hpc/controller.slurm`
- Modify: `ti_current_repair/repeatability_v2/hpc/submit.sh`
- Modify: `ti_current_repair/repeatability_v2/README.md`
- Test: `ti_current_repair/repeatability_v2/tests/test_hpc.py`
- Test: `ti_current_repair/repeatability_v2/tests/test_production_controller.py`

**Interfaces:**
- Consumes: controller engine interfaces from Tasks 1--3.
- Produces: `initial-submit`, `attach-controller`, and internal `advance-controller` commands plus safe `submit.sh run|resume` actions.

- [ ] Write failing CLI/shell tests proving exact 4.6.0 module use, controller dependencies, preserved receipt, initial non-eager behavior, resume behavior, and no 4.0.1 references.
- [ ] Run focused tests and confirm expected failures.
- [ ] Implement the CLI entries, controller script, thin shell actions, and operator documentation.
- [ ] Run focused tests, `bash -n`, and `shellcheck` and confirm they pass.
- [ ] Commit.

### Task 5: Backward-compatibility and full verification

**Files:**
- Modify only files required by discovered regressions, with a failing regression test first.

**Interfaces:**
- Consumes: the complete controller implementation.
- Produces: verified branch ready for integration.

- [ ] Run the full repeatability-v2 test suite and read all failures.
- [ ] For each real regression, add a focused failing test before the minimal fix.
- [ ] Run the full suite, `bash -n`, `shellcheck`, `git diff --check`, and controller dry-run tests.
- [ ] Review the final diff against every design constraint and record any ruling.
- [ ] Commit final documentation or regression fixes.

