# ForensiXplain Completion Report

Date: 2026-12-09
Working branch: `feature/table7-baseline-comparison`
Starting commit for this pass: `21cd6d6` (the audit reports commit)

## Completion summary

This pass repaired correctness defects that could create misleading results, added regression tests, integrated a read-only investigator dashboard into the active branch, and replaced the generic README with instructions tied to the current implementation. The work stopped where required evidence is unavailable. No model results were fabricated, and no existing research output under `results/` or case data under `data/` was rewritten.

Estimated verified research-project completion: approximately **58% (±10 percentage points)**. This is a reasoned project estimate rather than a code-coverage metric. Core M57 components, safeguards, tests, and a dashboard are present; source provenance, defensible cross-dataset results, complete benchmark evidence, branch reconciliation, and the manuscript remain incomplete.

## Work completed

- Normalization now raises on malformed existing evidence CSVs rather than silently dropping their observations. It writes normalized output atomically, parses nullable integral PIDs, rejects fractional/invalid PIDs, and keeps PID 0 valid in process relationships.
- MalMem evaluation no longer uses `y_true` as `y_pred`; missing prediction-level output produces an explicit error. OpTC is no longer marked ready while telemetry and label mapping are missing.
- MalMem splitting now requires source-disjoint groups and links repeated feature vectors across source IDs. The local dataset cannot meet this requirement because all benign records have the same generic `Filename`; it is blocked from supervised evaluation.
- Figure 13 generation no longer embeds metric constants. It requires saved held-out predictions and a split manifest tied to the dataset hash, disjoint source groups, and exact train/test sample IDs. New outputs use versioned filenames; existing Figure 13 outputs remain untouched and unverified.
- Temporal detector reporting distinguishes predicted-normal scored events from unscored boundary events.
- Added a test that refits the saved M57 temporal configuration in memory and checks the saved scores and flags.
- Added a test that recalculates Figure 9 mean-absolute SHAP values from the saved graph SHAP CSV.
- Added a Streamlit dashboard using the current event-level artifacts. It keeps detector rankings separate, joins explanations/evidence by `logical_event_id`, and shows the MalMem evaluation blocker without fitting a model.
- Made tests write generated evaluation and Table 7 files to temporary paths. MalMem model tests use small synthetic data rather than repeated large fits on a split that cannot support source-level generalization.
- Added `psutil` to `requirements.txt` because the existing benchmark imports it.
- Updated `README.md`, `IMPLEMENTATION_STATUS.md`, `RESEARCH_VALIDATION_REPORT.md`, `REMAINING_WORK.md`, `CODEX_EXECUTION_PLAN.md`, `REPOSITORY_AUDIT.md`, and `BRANCH_AUDIT.md`.

## Verified research artifacts

- M57-Jean has 47 logical process events; the temporal model scores 46 after excluding the event with no previous-event context. There is no verified event-level anomaly ground truth. Its outputs remain retrospective unsupervised rankings.
- The saved temporal detector scores/flags reproduce from the saved temporal feature CSV with the documented 500-tree Isolation Forest, contamination 0.10, and random state 42.
- Figure 9 mean absolute SHAP values from the saved graph SHAP CSV reproduce as: `process_changed` 0.2772395530, `command_line_count` 0.2068992228, `child_count` 0.1888982366.
- Table 7 is a proxy ranking/overlap comparison, not detection accuracy. The code uses raw-score fusion; the controlled fusion artifact separately uses cohort-normalized temporal and graph-only scores. They remain separate results.
- Local MalMem data: 58,596 rows, 55 numeric features, SHA-256 `cc7a637a174ffe797e0af0375bce3c09561f0dc8b8115c0a6292718034f5012a`. All 29,298 benign rows use the single generic `Filename` value `Benign`, which prevents a source-isolated two-class holdout. No local MalMem classifier was trained and no replacement metrics were produced.
- OpTC telemetry and event labels are absent. No quantitative OpTC result is available.
- Existing runtime tables disagree and the current profiler does not capture full process-tree memory or the full pipeline. No new runtime/memory values are reported.
- No manuscript is present. Submission readiness cannot be established without the final protocol, valid dataset evidence, controlled runtime results, and a manuscript to review.

## Tests and quality checks

Command:

```powershell
python -m pytest -q
```

Result: **160 passed, 0 failed, 0 skipped; 2 protobuf deprecation warnings; 53.29 seconds**. The warnings originate in installed protobuf dependencies.

Additional checks:

- `git diff --check` passed.
- `git diff --name-only -- results data` returned no changes.
- Streamlit `AppTest` started the dashboard without exceptions.
- Focused Figure 13 and ground-truth safeguard suite: 21 passed, 2 warnings.

No Phase 10 rerun, full SHAP generation, runtime benchmark, or MalMem/OpTC supervised experiment was run.

## Remaining blockers, in priority order

1. Obtain versioned M57 source evidence and extraction provenance; decide whether to ingest `netscan` and `netstat`; resolve PID reuse and source traceability.
2. Obtain MalMem sample/source IDs for both classes, then generate a dataset-hash-bound group split, held-out prediction file, confusion matrix, and manifest before reporting metrics.
3. Obtain OpTC host telemetry and reviewed event-level label mappings.
4. Choose one fusion formula/cohort for the paper, align Tables 6/7 and reports, and evaluate utility only with a valid criterion.
5. Align graph SHAP with its stated target and make temporal SHAP stochastic settings explicit; regenerate outputs only after the target tests pass.
6. Replace the incomplete Table 9 profiler with repeatable full-pipeline timings and process-tree peak memory, and generate raw/paper tables from one run record set.
7. Reconcile branch histories, consolidate duplicate writers, and create one configurable end-to-end runner with input/output manifests.
8. Write the research manuscript only after the evidence and experiment protocol are frozen. No manuscript was drafted in this pass.

See `REMAINING_WORK.md` for source paths, acceptance conditions, and current reproduction commands.

## Git summary

- Branch used: `feature/table7-baseline-comparison`.
- No remote branch was merged, no pull request was changed, and no push was performed.
- Completion code is committed locally at `857b4dc` on `feature/table7-baseline-comparison`. The branch is ahead of `origin/feature/table7-baseline-comparison`; nothing was pushed. The worktree was clean immediately after the code commit.
