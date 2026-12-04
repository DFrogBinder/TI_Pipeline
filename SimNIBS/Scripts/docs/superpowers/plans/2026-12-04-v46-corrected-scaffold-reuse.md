# SimNIBS 4.6 Corrected Scaffold Reuse Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make SimNIBS 4.6 scaffold preparation follow the proven corrected-map-first 4.0.1 lifecycle without changing campaign scope or orchestration.

**Architecture:** Adapt the existing repeatability-v2 scaffold API rather than adding a new workflow. Schema-3 receipts prove that the corrected map was installed before temporary meshing and EEG-cap generation; existing schema-2 scaffolds are rebuilt through new append-only attempts.

**Tech Stack:** Python 3, SimNIBS CHARM/meshmesh, nibabel, pytest, JSON receipts.

**Spec:** `docs/superpowers/specs/2026-12-04-v46-corrected-scaffold-reuse-design.md`

## Global Constraints

- Preserve 10 subjects, 1,600 TI simulations and 3,200 component solves.
- Do not change modules, Slurm resources, concurrency, retry semantics, output roots or source maps.
- Never resample or overwrite the approved source corrected maps.
- Preserve failed attempts and promote a receipt only after complete validation.

## Review Focus

- A one-empty-slice cross-version grid difference must not block corrected-map installation.
- The cap-generating temporary mesh must observe the installed corrected map.
- A stale schema-2 receipt must not be reused.
- A failure after segmentation must not write a ready receipt or erase the failed attempt.
- Temporary meshes must be validated and then removed without removing the installed label or cap.

---

### Task 1: Characterize the proven scaffold lifecycle

**Files:**
- Modify: `ti_current_repair/repeatability_v2/tests/test_execution_cache.py`
- Modify: `ti_current_repair/repeatability_v2/scaffold.py`

**Interfaces:**
- Consumes: `prepare_subject_scaffold(...)`
- Produces: schema-3 scaffold receipt with corrected-label-first cap provenance.

- [x] Write regression tests for command order, mismatched empty-padding grids, corrected-label installation before `--mesh`, temporary-mesh deletion, and schema-2 invalidation.
- [x] Run the focused tests and verify they fail for the old full-CHARM/equality-check implementation.
- [x] Implement the minimal corrected-map-first lifecycle and atomic receipt promotion.
- [x] Run the focused tests and verify they pass.

### Task 2: Update receipt consumers and campaign validation

**Files:**
- Modify: `ti_current_repair/repeatability_v2/simnibs_adapter.py`
- Modify: `ti_current_repair/repeatability_v2/campaign_validation.py`
- Modify: `ti_current_repair/repeatability_v2/tests/test_campaign_validation.py`

**Interfaces:**
- Consumes: schema-3 scaffold receipts.
- Produces: fail-closed direct-mesh and campaign validation.

- [x] Write failing tests rejecting old or incomplete cap provenance and accepting complete schema-3 receipts.
- [x] Update both consumers to enforce the schema-3 corrected-label-first contract.
- [x] Run focused validation and adapter tests.

### Task 3: Wire montage electrodes and verify compatibility

**Files:**
- Modify: `ti_current_repair/repeatability_v2/worker.py`
- Modify: `ti_current_repair/repeatability_v2/tests/test_execution_cache.py`
- Modify: `ti_current_repair/repeatability_v2/README.md`

**Interfaces:**
- Consumes: configured montage presets and `targets.csv`.
- Produces: deduplicated required-electrode set recorded and validated in each scaffold receipt.

- [x] Add a failing worker/scaffold test for required electrode propagation.
- [x] Derive required electrodes from the existing stimulation resolver and pass them to scaffold construction.
- [x] Document the corrected-map-first recovery behavior and schema invalidation.
- [x] Run the complete repeatability-v2 test suite, compilation, shell checks and diff review.
