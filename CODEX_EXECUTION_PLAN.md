# Codex Execution Plan and Milestones

Status: completion pass finished on 2026-12-09; local commit is pending final staging review. The initial audit files are committed at `21cd6d6`; the implementation below is on the same branch. No branch was merged, no historical output was overwritten, and nothing was pushed.

## Milestone 0 — Verify starting state

- Confirmed current branch `feature/table7-baseline-comparison` and starting commit `21cd6d6`.
- Starting tracked worktree was clean; the six audit reports are committed on this branch.
- Refreshed remote refs; `origin/feature/graph-validation` remained `63019e0`; no current remote branch advanced.
- Compared current Table 7, local `main`, the graph-validation ref, and dashboard branch. Kept the active branch as the working base; branch integration remains an explicit publication decision.

## Milestone 1 — Correctness and preservation fixes

Completed in source/tests:

- `src/normalization/memory_normalizer.py` now fails on malformed present inputs, preserves the prior output on parsing failure, writes output atomically, supports package import, and validates integral PIDs without truncation.
- `src/evaluation/ground_truth_evaluation.py` no longer uses labels as MalMem predictions; M57 inputs are separated from the output directory for testability; OpTC readiness is no longer hard-coded true.
- `src/data/malmem_data.py` now requires source-isolated groups and links repeated feature vectors across sources. It refuses the current local dataset because all benign rows share one generic `Filename` value.
- `src/visualization/generate_figure13.py` no longer embeds metric constants. It requires held-out prediction rows and a manifest tied to a dataset hash and disjoint source groups before writing new results.
- `src/anomaly/temporal_isolation_forest.py` reports predicted-normal scored events separately from unscored boundary rows.
- Test result writers for ground-truth evaluation and Table 7 use temporary output directories; MalMem API tests train on small synthetic data rather than fitting large forests to an invalid split.

## Milestone 2 — Explanation/artifact checks

- Added regression verification that the saved temporal detector scores and flags reproduce from the feature CSV.
- Added a regression check for the three Figure 9 global mean-absolute SHAP values from the saved SHAP CSV.
- The graph SHAP target is still not proven to equal the final Isolation Forest anomaly score. No replacement SHAP output was generated.
- Saved M57 comparison values remain unsupervised ranking agreement; no accuracy metrics were created.

## Milestone 3 — Dashboard and tests

- Added `app/app.py` and `app/data_loader.py` on the current branch. Loaders use current temporal/graph file names, rank within detector, join explanations by `logical_event_id`, display saved fusion/timeline/graph/evidence, and disclose the MalMem source-identity blocker.
- Added loader and Streamlit startup tests. Startup testing found and fixed a width-API mismatch with the installed Streamlit package.
- Final full suite: `python -m pytest -q` — 160 passed, 2 protobuf dependency deprecation warnings in 53.29 seconds.

## Milestone 4 — Documentation and remaining evidence

- Replaced the generic README with implementation/setup/data/reproduction limitations.
- Updated `IMPLEMENTATION_STATUS.md` and `REMAINING_WORK.md`; this execution plan records the completed actions.
- Completed final checks: reran the full suite after the Figure 13 generator update, `git diff --check` passed, and `git diff --name-only -- results data` returned no changed research outputs. Final diff review and staging are the remaining steps before the authorized local commit; no push is planned without approval.
- Runtime benchmarks, Phase 10 rerun, MalMem/OpTC supervised evaluation, and paper drafting remain blocked or deferred as detailed in `REMAINING_WORK.md`. No fabricated output was produced.

## Reproduction commands

Full tests:

```powershell
python -m pytest -q
```

Dashboard:

```powershell
streamlit run app/app.py
```

The M57 stage commands and existing output paths are in `README.md`. They overwrite current stage outputs and should be run against a copy or after preserving the current artifacts. The Table 9 scripts are not endorsed as final measurements. Figure 13 must not be regenerated until the prediction CSV and split manifest described in `REMAINING_WORK.md` are present.
