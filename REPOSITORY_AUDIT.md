# ForensiXplain Repository Audit

Audit date: 2026-12-09  
Repository: https://github.com/iamanshulhere/ForensiXplain-Project  
Audited checkout: feature/table7-baseline-comparison at 0c6ea79 (2026-11-18)  
Comparison base: local main at 925bad6 (2026-09-07), 12 commits ahead of origin/main at 55a7cde  
Fetched remote update: origin/feature/graph-validation advanced from b183c32 to 63019e0 (2026-11-17)

## Completion-pass update

The six audit reports were committed on `feature/table7-baseline-comparison` at `21cd6d6`. A later completion pass continued on that same branch. It added fail-closed normalization, MalMem/OpTC evaluation safeguards, a guarded Figure 13 generator, score/artifact regression checks, a Streamlit dashboard, and revised documentation. The final suite reports 160 passed and 2 dependency deprecation warnings. Research outputs under `results/` and derived case data under `data/` were not changed. See `FINAL_COMPLETION_REPORT.md` and `IMPLEMENTATION_STATUS.md` for current results and remaining blockers; the sections below preserve the original audit snapshot.

## Executive assessment

The repository has substantial M57-Jean implementation and generated artifacts: normalization, timeline construction, temporal and graph features, Isolation Forest scoring, SHAP output, evidence attribution, score fusion, baseline comparison, ablation, and robustness sensitivity code. The current Table 7 output can be regenerated in memory from local saved inputs and matches its CSV and text report exactly. The six M57 model-pair comparison values also recalculate to the saved values at their displayed precision.

That evidence does not establish forensic detection accuracy. M57-Jean has no independent event-level anomaly labels, and the implemented detectors score the same small cohort used to fit them. The repository does not contain a validated, shared train/test protocol for the M57 pipeline. Future-window temporal features, complete-graph features, and full-cohort normalization explicitly limit the work to retrospective analysis.

Cross-dataset generalization, runtime/memory measurement, and paper readiness remain incomplete. MalMem2022 is a separate sample-level Random Forest task, not a temporal-graph evaluation. Its saved metrics are hard-coded by a figure script, the current local grouped split differs from an unmerged test's expected counts, and source filenames still overlap across the split. OpTC telemetry is not present. Runtime artifacts disagree across branches and between raw and paper-ready tables. No research manuscript is present.

## Completion estimate

Estimated verified research-project completion: approximately 52%.

This is a reasoned project-level estimate, not a code-coverage or test-pass metric. It credits the M57 implementation and saved analysis artifacts, while discounting the unmerged state, missing raw-data provenance, unverified model/SHAP regeneration, incomplete cross-dataset evaluation, invalid or incomplete benchmark evidence, and absent manuscript. A reasonable uncertainty band is ±10 percentage points until the source-of-truth branch and experiments are reviewed.

## Verified work

- The working checkout is the Table 7 comparison branch. It has 47 logical process events; 46 are scored by the temporal detector. Graph anomaly and SHAP files contain 47 rows; fused anomaly output contains the common 46-event cohort.
- The local M57 normalized event CSV has 1,701 rows. The timestamped timeline has 94 observations, the logical process-start timeline has 47 rows, and 1,607 events are retained as untimestamped. Temporal anomaly scoring does not cover those 1,607 untimestamped records.
- The repository contains temporal, graph-aware, and graph-only Isolation Forest implementations across the active branch and local main. The active branch has temporal and graph-aware scoring; graph-only scoring is in the local main pipeline and fetched graph-validation history.
- The current Table 7 generator recomputes the saved four-row CSV and report exactly in memory from available local files. The operation read files only and did not rewrite output.
- M57 comparison output correctly labels itself unsupervised/proxy evaluation and reports ranking overlap and Kendall rank association. It does not claim accuracy.
- Ablation and Phase 10 robustness code and artifacts exist. Their saved reports describe a shared 46-event cohort, feature groups, retrospective scope, and sensitivity checks. Their model fits were not rerun during this audit.
- The fetched graph-validation branch adds handover and Phase 11 documents, a MalMem table generator, alternative figures, and an explicit N/A runtime table. These are unmerged and conflict with the current Table 7 branch's evaluation files and measured-runtime artifacts.

## Highest-priority risks

| Priority | Finding | Evidence and consequence |
|---|---|---|
| Critical | MalMem fallback uses labels as predictions | src/evaluation/ground_truth_evaluation.py sets y_pred_binary equal to y_true when malmem_evaluation.csv is absent. Calling this branch can create perfect label-copy metrics. |
| Critical | MalMem holdout is not source-grouped | src/data/malmem_data.py groups by identical feature vectors, not Filename. In the local data, 121 filename groups overlap between train and test; 51.4% of test rows have a filename also in training. This weakens independent sample generalization claims. |
| High | Results do not have a single canonical branch | Local main, Table 7, dashboard, and fetched graph-validation have diverged implementations and incompatible artifact sets. |
| High | Fusion has different formulas | temporal_graph_fusion.py min-max normalizes component scores over the cohort; generate_table6.py and generate_table7.py use direct raw-score averaging. A nominal 0.5/0.5 weight does not mean equal influence when score scales differ. |
| High | Runtime table is not consistent or complete | table9_runtime_memory.csv and table9_paper_ready.csv contain different timings. Memory is 4.18 MB for every stage in the raw file, and the profiler misses worker-process memory. Key stages are omitted. |
| High | Graph SHAP target is ambiguous | graph_shap.py recreates the detector score but passes the IsolationForest object to TreeExplainer, whose explained output is documented in the code as raw tree output, not the negative decision_function score used for anomaly ranking. |
| High | Data reproducibility depends on ignored files | datasets/ and data/extracted/ are ignored. The present machine has local MalMem, OpTC PDF, and M57 Volatility outputs, but a clean clone does not receive them or a dataset checksum. |
| Medium | Point-in-time interpretation is not supported | events_next_* features, full reconstructed graph metrics, and full-cohort scaling use future or whole-case context. Reports disclose this retrospective scope. |
| Medium | Dashboard is not in the current checkout | It exists only on feature/streamlit-dashboard. Its loader mixes older temporal output names with newer graph output names. |
| Medium | Paper artifacts are not a paper | There is no manuscript file. Tables, figures, README text, and short experiment reports cannot be cross-checked against a paper narrative. |

## Dataset and evidence scope

M57-Jean is implemented as a retrospective memory-forensics example. The local checkout has extracted plugin CSVs and normalized data, but the extracted files are ignored and the original memory image is not present. The normalizer handles pslist, pstree, cmdline, dlllist, and malfind; extracted netscan and netstat files are not normalized by that module.

MalMem2022 labels are sample-level Class values and cannot be mapped to logical event IDs. A separate RandomForestClassifier exists, but the checked-in figure values are not a saved prediction-level evaluation. The local dataset is ignored and has no repository-pinned version or checksum.

The local OpTC Red Team ground-truth PDF is ignored. The required host telemetry and event-label mapping are absent. The PDF alone does not support event-level precision, recall, F1, or accuracy.

## Research outputs

Present outputs include M57 timeline, features, anomaly scores, SHAP tables, attribution tables, investigator reports, figures, fusion, Table 7, ablation, Phase 10, and two runtime tables. The active branch also has a Table 8 image but no Table 8 CSV or image generator in its current source tree. The fetched graph-validation branch has a separate MalMem table generator, but no generated table8_malmem_evaluation.csv is recorded in that branch.

The image results/table8_cross_dataset_generalization.png is a readiness summary: M57 has no event F1, MalMem reports sample-level F1, and OpTC is marked unavailable. It does not show a single model evaluated across datasets.

## Repository and paper status

The README on the checked-out branch is a generic project description. It does not document the implemented experiment outputs, source-of-truth branch, or present limitations in enough detail to reproduce the results. The fetched HANDOVER.md has stale references to grouped MalMem scripts, Table 11 files, and a runtime script that are absent from that branch tree. Documentation is evidence to verify, not a substitute for source/output comparison.

No .tex, .docx, or paper PDF is present. Results interpretation exists in some experiment reports, but there is no manuscript-level baseline, ablation, robustness, cross-dataset, SHAP, or runtime discussion, limitations section, or conclusion.

## Test and execution scope of this audit

Test files were inspected but no test suite was run. No model training, SHAP regeneration, ablation, robustness sweep, or runtime benchmark was run. The only recomputations were read-only: Table 7 was rebuilt in memory, M57 model-pair comparison metrics were recalculated from saved score files, and the local MalMem split was inspected without fitting a classifier.

See BRANCH_AUDIT.md for branch and PR detail; IMPLEMENTATION_STATUS.md for component status; RESEARCH_VALIDATION_REPORT.md for metrics and dataset checks; REMAINING_WORK.md and CODEX_EXECUTION_PLAN.md for the ordered work plan and reproduction commands.
