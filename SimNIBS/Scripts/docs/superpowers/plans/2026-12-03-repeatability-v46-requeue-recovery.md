# SimNIBS 4.6 Repeatability Requeue Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make worker failure status trustworthy and prepare a safe full-scope resume using existing validated outputs.

**Architecture:** Keep the existing repeatability-v2 stage graph, controller and validation code. Adapt the proven checked-requeue shell pattern in the v2 worker, then reuse `initial-submit` with a new receipt for recovery.

**Tech Stack:** Bash, Slurm, Python 3, pytest, SimNIBS 4.6.0.

**Spec:** `docs/superpowers/specs/2026-12-03-repeatability-v46-requeue-recovery-design.md`

## Global Constraints

- Full scope remains 10 subjects, 2 targets, 2 conditions, 40 repeats and 1,600 simulations.
- Preserve `SimNIBS/4.6.0-foss-2025b`, Sheffield partition, 8 CPUs, 32 GB, 08:00:00 and concurrency 50 for scientific tasks.
- Preserve all existing output roots and failed receipts; recovery uses a new receipt.
- Do not submit HPC jobs from the local agent.

## Review Focus

- A failed requeue must not yield worker exit status zero.
- A successful first requeue must retain the existing zero exit used to hand control back to Slurm.
- A second failed attempt must return the original task exit status without another requeue.
- Module or SimNIBS-version checks must still fail closed.
- Recovery must reuse valid outputs and keep the original receipt immutable.

---

### Task 1: Checked Worker Requeue

**Files:**
- Modify: `ti_current_repair/repeatability_v2/hpc/worker.slurm`
- Modify: `ti_current_repair/repeatability_v2/tests/test_hpc.py`

**Interfaces:**
- Consumes: `SLURM_JOB_ID`, `SLURM_RESTART_COUNT`, the existing `run-stage` exit code and `scontrol requeue`.
- Produces: zero only after an accepted first requeue; otherwise a nonzero task exit.

- [ ] **Step 1: Write integration-style tests using fake `module`, `python` and `scontrol` executables**

Add tests proving rejected requeue returns nonzero and accepted requeue returns zero.

- [ ] **Step 2: Run the rejected-requeue test**

Run: `python -m pytest ti_current_repair/repeatability_v2/tests/test_hpc.py -k worker_requeue -q`

Expected: FAIL because the current worker exits zero after a rejected requeue.

- [ ] **Step 3: Adapt the proven checked-requeue pattern**

Capture `scontrol requeue` output and status. Print the scheduler response. Exit nonzero when the request is rejected; exit zero only when accepted.

- [ ] **Step 4: Run focused and full verification**

Run the focused tests, the complete repeatability-v2 suite, `bash -n`, ShellCheck when installed, compile checks and `git diff --check`.

- [ ] **Step 5: Commit**

Commit the worker, tests, design and plan together as the minimal recovery change.

### Task 2: Prepare the User-operated Recovery Handoff

**Files:**
- Modify: `ti_current_repair/repeatability_v2/hpc/submit.sh`
- Modify: `ti_current_repair/repeatability_v2/tests/test_hpc.py`
- Modify: `ti_current_repair/repeatability_v2/README.md`

**Interfaces:**
- Consumes: existing `initial-submit`, a new `V2_SUBMISSION_RECEIPT`, and existing output/cache roots.
- Produces: `submit.sh recover-initial-wave`, a concise recovery procedure that reruns the full initial wave while reusing valid outputs.

- [ ] **Step 1: Write launcher tests for recovery receipt and delegation rules**

Use a fake Python executable to prove the action delegates to `initial-submit` with the new receipt and refuses an already-existing recovery receipt.

- [ ] **Step 2: Run the tests and verify they fail because the action does not exist**

Run: `python -m pytest ti_current_repair/repeatability_v2/tests/test_hpc.py -k recover_initial_wave -q`

Expected: FAIL.

- [ ] **Step 3: Add the minimal `recover-initial-wave` wrapper**

Require `V2_PREVIOUS_SUBMISSION_RECEIPT`, a distinct explicit `V2_SUBMISSION_RECEIPT`, and `V2_RECOVERY_CONFIRMATION=recover-full-initial-wave-810`; delegate to the existing `initial-submit` CLI.

- [ ] **Step 4: Add a recovery section documenting immutable old receipt and new receipt requirements**

- [ ] **Step 5: Verify documentation paths, numerical scope and command safety**

Run: `python -m pytest ti_current_repair/repeatability_v2/tests/test_hpc.py -q`

Expected: PASS.

- [ ] **Step 6: Commit**

Commit documentation separately if Task 1 was already committed.

