# Codex Execution Plan

Status: audit complete; implementation is intentionally paused for review. This is a proposed sequence only. No existing project file was modified by the audit. The only planned repository additions are the six audit reports requested by the user.

## Gate 0 — Review audit and confirm repository base

Review BRANCH_AUDIT.md, IMPLEMENTATION_STATUS.md, RESEARCH_VALIDATION_REPORT.md, and REMAINING_WORK.md. Confirm which branch is intended to become the canonical base and whether the 12 local-main commits ahead of origin/main are the intended publishing history.

Do not merge feature branches, update PRs, or replace historical artifacts until the branch and result provenance decisions are made. No approval is requested by this audit.

## Phase 1 — Select and reconcile source

1. Start from the intended mainline and inventory its exact input/output files.
2. Compare local main, integration/all-features, feature/table7-baseline-comparison, fetched origin/feature/graph-validation, and feature/streamlit-dashboard.
3. Preserve potentially validated historical artifacts. Mark conflicting alternatives and identify their generator, Git SHA, input hash, and feature/configuration differences before selecting one.
4. Keep the core runner and current Table 7/ablation/Phase 10 modules in one versioned workflow.
5. Choose one temporal feature writer and one evidence/explanation schema. Retain compatibility only where a demonstrated consumer needs it.

Deliverable: a branch-level integration proposal with a file-by-file source-of-truth map. No implementation before the audit review.

## Phase 2 — Fix evaluation correctness

1. Remove the label-as-prediction fallback in src/evaluation/ground_truth_evaluation.py.
2. Make OpTC readiness derive from telemetry and label-map state, not a hard-coded true value.
3. Replace feature-only MalMem grouping in src/data/malmem_data.py with source-isolated grouping and a versioned split manifest. Ensure both duplicate feature vectors and source IDs cannot cross partitions.
4. Regenerate MalMem metrics from saved held-out predictions and confusion counts. Delete no existing result during this audit; after review, write new versioned outputs and identify old constants as historical.
5. Select one fusion definition and update Table 6, Table 7, evaluation reports, and tests.
6. Fit comparison baselines on a common cohort and record any deliberately different fitting cohorts.

Deliverable: evaluation protocol and updated output provenance. Do not describe M57 rankings as accuracy.

## Phase 3 — Validate explanations and evidence

1. Pin Python and package versions, model configuration, and any stochastic explainer seed.
2. Verify temporal refit scores against temporal_anomalies.csv.
3. Verify graph SHAP explanations target the exact score function, with an additivity/reconstruction check.
4. Trace each evidence ID to source file, row/offset, and source artifact hash.
5. Resolve PID reuse and duplicate logical event IDs.

Deliverable: deterministic, evidence-traceable explanation outputs with a stated retrospective scope.

## Phase 4 — Build a real runtime and memory benchmark

1. Define full pipeline stages and required inputs/outputs.
2. Add child-process/tree memory measurement and record psutil as a dependency or use a pinned alternative.
3. Capture run-level timings and environment; repeat with a documented median and spread.
4. Check each output is fresh after its stage and stop the run on stage failure.
5. Generate the raw table and paper-ready table from the same run records.
6. Keep the current raw and N/A tables as separate historical records until provenance is decided.

Deliverable: reproducible Table 9 dataset, figure/table generator, and limitations statement. Do not run the current benchmark as a substitute: it omits stages and includes a long temporal permutation-SHAP run.

## Phase 5 — Validate datasets separately

1. M57-Jean: preserve no-label status; evaluate ranking stability and evidence linkage only unless independent reviewed event labels are obtained.
2. MalMem2022: report sample-level performance on a source-isolated holdout, with dataset hash, split manifest, class counts, prediction output, and confusion matrix.
3. OpTC: ingest telemetry and map documented attack activity to unique event IDs before supervised metrics.
4. Replace Table 8's generalization title with wording that accurately describes a dataset-readiness summary unless a shared-model transfer study is completed.

Deliverable: dataset-appropriate metrics with no unit conflation.

## Phase 6 — Repair dashboard and documentation

1. Update feature/streamlit-dashboard:app/data_loader.py to use current artifact names.
2. Update app/app.py so candidates retain model identity and are ranked only within compatible score semantics.
3. Test empty/missing files and event/evidence row alignment.
4. Replace README and fetched HANDOVER documentation only after the final pipeline and output schema are stable.

Deliverable: a dashboard that displays the same row/model/evidence lineage as saved outputs and current project documentation.

## Phase 7 — Research paper and final validation

After source, data, metrics, SHAP, and runtime are reproducible, prepare the paper discussion for baselines, ablation, robustness, cross-dataset scope, explanations, runtime, limitations, and conclusions. Include confidence/uncertainty appropriate to a single small M57 case and avoid claims of accuracy where labels do not exist.

Then review source paths and regenerate only approved outputs. Run the test suite after dependency/data version decisions. Save run logs and output hashes. This audit did not run tests or expensive experiments.

## Source-derived reproduction commands

Core M57 pipeline on local main at 925bad6:

    python run_pipeline.py

This file is absent from the checked-out Table 7 branch, and the core runner does not generate the Table 7, ablation, or Phase 10 outputs.

The current Table 7 branch exposes individual stages and evaluation modules; see REMAINING_WORK.md for the complete ordered command list. Key research commands include:

    python -m src.evaluation.generate_table7
    python -m src.evaluation.temporal_graph_fusion
    python -m src.evaluation.ablation_study
    python -m src.evaluation.phase10_robustness

The fetched graph-validation branch's model-backed MalMem command is:

    python -m src.evaluation.generate_table8

The runtime commands currently in source are:

    python scripts/benchmark_table9.py
    python scripts/prepare_table9.py

These are not endorsed as final measurements. They write result files and the first command executes the expensive temporal SHAP stage. No command above was executed during this audit.
