# Branch and Pull Request Audit

Audit date: 2026-12-09  
Remote: https://github.com/iamanshulhere/ForensiXplain-Project.git  
Merge-status baseline: local main at 925bad6. GitHub origin/main is 55a7cde.

## Completion-pass update

The audit report commit is `21cd6d6` on the active `feature/table7-baseline-comparison` branch. The completion work remained on this branch and its code was committed locally at `857b4dc`; a documentation consistency follow-up is included after that commit. No feature branch was merged, no pull request was changed, and nothing was pushed. Refreshed remote refs remained at the heads listed below.

## Repository state

The branch-head tables below are the fetched audit snapshot before local completion commits. At completion, the active checkout is `feature/table7-baseline-comparison` with local completion commit `857b4dc`; the remote branch heads and PR status were not changed. At the time of the initial audit the tracked worktree was clean. A fetch was performed; only origin/feature/graph-validation advanced, from b183c32 to 63019e0. The local feature/graph-validation ref remains at d8f7c27 and is 16 commits behind that fetched remote ref.

Local main is 12 commits ahead of origin/main. Local main and origin/feature/task-name point to the same commit, 925bad6. The GitHub PR target is the remote main, not this local ahead-of-origin snapshot. Branch merge status below therefore means ancestry contained by local main; it does not mean a GitHub PR was merged.

## Local branches

| Local branch | Head | Date | Latest commit | Relative to local main | In local main? |
|---|---|---:|---|---:|---|
| main | 925bad6 | 2026-09-07 | Refresh M57-Jean pipeline outputs | 0 / 0 | Yes |
| feature/forensic-regression-tests | d920f38 | 2026-09-18 | Add graph explanation generator regression tests | 0 / 6 | No |
| feature/graph-shap | 3f60d98 | 2026-09-09 | temporal_shap_explanations.csv | 12 / 5 | No |
| feature/graph-validation | d8f7c27 | 2026-10-01 | Add temporal-graph fusion evaluation and research figures | 12 / 13 | No; stale local ref |
| feature/investigator-interface | 244f57a | 2026-09-25 | Add graph explainability regression tests | 0 / 13 | No |
| feature/streamlit-dashboard | 9a37c90 | 2026-09-29 | adding anomly_results & shap_figure | 12 / 16 | No |
| feature/table7-baseline-comparison | 0c6ea79 | 2026-11-18 | Add Figure 9 global graph SHAP importance | 12 / 29 | No; current checkout |
| feature/temporal-graph-fusion | bc5bdb6 | 2026-09-09 | Merge graph-shap into integration branch | 0 / 8 | No |
| feature/temporal-if-validation | 244f57a | 2026-09-25 | Add graph explainability regression tests | 0 / 13 | No |
| integration/all-features | bc5bdb6 | 2026-09-09 | Merge graph-shap into integration branch | 0 / 8 | No |

The left/right counts are commits unique to main / commits unique to the branch.

## Remote branches after fetch

| Remote branch | Head | Date | Latest commit | Relative to local main | In local main? |
|---|---|---:|---|---:|---|
| origin/main | 55a7cde | 2026-09-06 | updating readme.md | 12 / 0 | Yes, ancestor |
| origin/feature/forensic-regression-tests | d920f38 | 2026-09-18 | Add graph explanation generator regression tests | 0 / 6 | No |
| origin/feature/graph-shap | 3f60d98 | 2026-09-09 | temporal_shap_explanations.csv | 12 / 5 | No |
| origin/feature/graph-validation | 63019e0 | 2026-11-17 | Prepare ForensiXplain project handover | 12 / 29 | No |
| origin/feature/streamlit-dashboard | 9a37c90 | 2026-09-29 | adding anomly_results & shap_figure | 12 / 16 | No |
| origin/feature/table7-baseline-comparison | 0c6ea79 | 2026-11-18 | Add Figure 9 global graph SHAP importance | 12 / 29 | No |
| origin/feature/task-name | 925bad6 | 2026-09-07 | Refresh M57-Jean pipeline outputs | 0 / 0 | Same commit as local main |
| origin/feature/temporal-if-validation | 244f57a | 2026-09-25 | Add graph explainability regression tests | 0 / 13 | No |
| origin/integration/all-features | bc5bdb6 | 2026-09-09 | Merge graph-shap into integration branch | 0 / 8 | No |
| origin/utkarsh-readme-update | 9c8f167 | 2026-09-06 | Update project README | 13 / 1 | No |

## History, merge state, and conflicting changes

Local main contains origin/main and origin/feature/task-name by ancestry. No other feature tip is merged into local main. GitHub lists the four PRs below as open, so do not confuse ancestry in this local clone with PR closure or remote integration.

The current main pipeline is in local main only: run_pipeline.py, pipeline_config.py, graph-only model/evidence/SHAP modules, and reporting modules are not present on the checked-out Table 7 branch. Conversely, the Table 7 branch carries evaluation, ablation, Phase 10, and runtime artifacts that are not in local main. A combined project needs to reconcile these two code lines.

The two latest research branches are not ancestors of one another. feature/table7-baseline-comparison and fetched origin/feature/graph-validation each have 16 commits unique to their side relative to one another. The graph-validation branch adds HANDOVER.md, Phase 11 readiness documentation, Table 8 model-generation source, new figures, and an N/A Table 9. It also deletes several Table 7 branch outputs and modules, including the ground-truth evaluation code/output set, the measured Table 9 files/script, and Figures 14/15. Do not merge either branch wholesale or discard the other branch's results without a source and provenance decision.

Repeated/overlapping implementations:

- src/temporal/temporal_features.py and src/anomaly/temporal_features.py both write data/features/M57-Jean/temporal_features.csv from different inputs and feature pipelines. The local main runner uses src/temporal/temporal_features.py.
- src/anomaly/features.py and src/anomaly/isolation_forest.py form a legacy process-level baseline alongside temporal and graph-aware models.
- src/evaluation/generate_table6.py uses raw score fusion; src/evaluation/temporal_graph_fusion.py uses normalized scores and a shared-cohort experiment.
- src/evaluation/model_comparison.py and local-main src/reporting/model_comparison.py serve different evaluation paths.
- evidence_attribution.py, temporal_evidence_attribution.py, graph_evidence_attribution.py, and graph_only_evidence_attribution.py are overlapping attribution engines.
- explanation_generator.py, temporal_explanation_generator.py, graph_explanation_generator.py, and graph-only explanation code overlap in reporting purpose.
- results contain legacy and current naming pairs such as isolation_forest_results.csv / temporal_anomalies.csv, shap_explanations.csv / temporal_shap_explanations.csv, and evidence_attribution.csv / temporal_evidence_attribution.csv.
- Figure 9 is used for both temporal graph evolution and global graph SHAP in the current branch. Figure numbering is not stable across branches.
- The runtime table is measured in feature/table7-baseline-comparison and N/A in fetched origin/feature/graph-validation.

## Open pull requests

GitHub's public pull-request list showed four open PRs. The gh command-line tool is not installed in this environment, so review/check metadata could not be queried through gh. PR pages for #1–#3 were readable; PR #4's detail page did not load through the read-only page tool, but its branch and source were inspected locally. No PR was changed.

| PR | Title and branch | Audit finding | Recommendation |
|---|---|---|---|
| [#1](https://github.com/iamanshulhere/ForensiXplain-Project/pull/1) | Update project README; utkarsh-readme-update at 9c8f167 | One README-only branch based on the older remote main. The active and local-main README states differ, and neither is an adequate verified results document. | Revise against the canonical source branch and validated artifacts. Do not merge the old README as the project truth. Close only if maintainers confirm it is superseded. |
| [#2](https://github.com/iamanshulhere/ForensiXplain-Project/pull/2) | Feature/graph shap; feature/graph-shap at 3f60d98 | The branch's diff from origin/main changes temporal feature/timeline/explanation code and adds temporal tests; it does not modify graph_shap.py. The PR title does not describe its visible delta. | Re-title/split and review the temporal fixes independently. Preserve useful regression tests; do not treat this PR as the graph-SHAP implementation. |
| [#3](https://github.com/iamanshulhere/ForensiXplain-Project/pull/3) | Integrate all feature branches; integration/all-features at bc5bdb6 | The branch is eight commits ahead of local main and includes README, temporal fixes, outputs, and tests. It is a plausible integration step, but it predates the Table 7 and graph-validation experiment branches. | Use as an integration candidate after reviewing its exact diff against the newer evaluation branch. Rebase/refresh the PR and resolve methodology/output conflicts before merge. |
| [#4](https://github.com/iamanshulhere/ForensiXplain-Project/pull/4) | Add Streamlit Investigator Dashboard; feature/streamlit-dashboard at 9a37c90 | The original PR has legacy temporal filenames and mixed score schemas. A read-only dashboard was independently integrated on the active branch with current artifact names, detector-specific ranking, event-ID joins, and startup/data-loader tests. The PR itself remains open and unchanged. | Review against the active-branch implementation; do not merge the original PR wholesale. Decide whether to close it as superseded only through the maintainers. |

Other branch recommendations:

- feature/forensic-regression-tests adds six graph-related regression files and a small graph detector edit. Keep the unique tests after duplicate-path review; integrate selectively rather than merging the entire branch.
- feature/investigator-interface and feature/temporal-if-validation point to the same commit. Retain one canonical branch if the work is still needed; their checked-in test names do not constitute independent implementations.
- feature/temporal-graph-fusion and integration/all-features point to the same commit.
- feature/table7-baseline-comparison contains the largest current-branch research output set. Preserve its code/artifacts while reviewing the unnormalized Table 7 fusion and runtime quality.
- fetched origin/feature/graph-validation contains useful Phase 11 and figure-generation work, but HANDOVER.md names grouped MalMem scripts, Table 11 outputs, and a benchmark script absent from its tree. Revise that document before relying on it.
- No open PR is listed for Table 7, graph-validation, or forensic-regression-tests.

## Merge recommendation

No branch is safe to merge wholesale from this audit alone. Use local main as the pipeline base only after confirming the owner intends to publish its 12 local commits. Bring in reviewed temporal fixes from integration/all-features, then reconcile the current Table 7 experiment source with the fetched graph-validation handover and dataset work. Keep dashboard changes separate until its schema and ranking logic are corrected. Preserve historical results until each artifact's source and validity are resolved.
