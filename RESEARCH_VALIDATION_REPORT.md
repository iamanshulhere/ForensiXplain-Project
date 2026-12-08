# Research Validation Report

Audit date: 2026-12-09  
Scope: saved results and source on feature/table7-baseline-comparison, with local main and fetched origin/feature/graph-validation compared where they contain alternate research code.

## Completion-pass validation update

This update supersedes the initial audit's implementation-state notes where stated below. Sections after this update retain the original artifact review and describe the findings before the code safeguards were added.

- Removed the MalMem label-as-prediction fallback from `src/evaluation/ground_truth_evaluation.py`. A missing prediction-level evaluation now raises `FileNotFoundError` and does not write metrics.
- OpTC's evaluation row now follows dataset registry readiness and reports telemetry/label mapping as absent.
- `src/data/malmem_data.py` now refuses to split when source IDs do not support independent groups and prevents identical feature rows from crossing otherwise valid partitions.
- The local ignored MalMem file SHA-256 is `cc7a637a174ffe797e0af0375bce3c09561f0dc8b8115c0a6292718034f5012a`. Inspection found 58,596 rows, 55 numeric features, and 29,298 benign rows whose `Filename` value is the single string `Benign`. Consequently this local export cannot produce a source-isolated holdout with both classes represented; no classifier was fit on it and no new MalMem metrics were generated.
- `src/visualization/generate_figure13.py` now requires held-out predictions plus a split manifest with dataset hash, source group IDs, and sample IDs. It retains existing Figure 13 outputs untouched when those inputs are absent. The committed Figure 13 metrics remain unverified historical artifacts.
- Normalization now fails on malformed present CSVs instead of silently dropping their observations, preserves the prior output if input processing fails, and parses nullable/integral PIDs without truncating fractional values.
- The Streamlit dashboard has been integrated into the current branch. It reads current event-level artifacts, ranks within detector, and uses logical event IDs for explanation/evidence joins. It does not train or report MalMem metrics.
- Saved M57 temporal scores/flags are regression-checked against an in-memory refit. Saved Figure 9 global SHAP values are regression-checked from the 47-row source CSV: `process_changed` 0.2772395530, `command_line_count` 0.2068992228, `child_count` 0.1888982366. The graph SHAP target still needs exact alignment with the final anomaly score.
- The saved M57 outputs were not regenerated. No Phase 10 sensitivity sweep, full SHAP generation, MalMem model training, OpTC evaluation, or runtime benchmark was run. Current Table 9 remains incomplete and inconsistent; no runtime values are presented as verified.
- No research manuscript is present. No manuscript text or research claims were invented.

The full test result and repository/Git summary are recorded in `FINAL_COMPLETION_REPORT.md` after the final validation pass.

## Dataset suitability

| Dataset | Labels and unit | Data available in this environment | What can be claimed |
|---|---|---|---|
| M57-Jean | No independent event anomaly labels; process-start event unit | 1,701 normalized events, 94 timestamped observations, 47 logical process events; extracted Volatility CSVs are local but ignored | Retrospective unsupervised ranking, overlap, fusion behavior, and evidence traceability only. No supervised accuracy, precision, recall, F1, or ROC-AUC. |
| MalMem2022 | Class labels at memory-sample level | Local 58,596-row CSV with 55 features, ignored by Git | A separate sample-level classifier is implemented. It is not event-level temporal/graph evaluation and does not establish cross-dataset transfer. The saved metrics are not validated by an output trace in the current branch. |
| OpTC | Attack narrative in ground-truth PDF; no aligned event labels in source | PDF is local and ignored; telemetry JSON is absent | No quantitative result. Ground-truth documentation without event telemetry and mapping is insufficient. |

## M57 metrics and cohort checks

M57-Jean has 47 logical process-start rows. The temporal model excludes the first event because it lacks a previous-event gap, leaving 46 scored events. The graph detector scores 47; temporal and graph SHAP files contain 46 and 47 rows respectively; fused output is the 46-event common cohort. These counts are consistent with the stated boundary-event design.

The saved model comparison reports a 46-event common cohort and six pairwise comparisons. From the saved score files, the current comparison function recalculates the displayed values:

| Pair | Top-five overlap | Jaccard | Kendall tau |
|---|---:|---:|---:|
| Temporal-only vs Graph-only | 1/5 | 0.1111 | 0.3055 |
| Temporal-only vs Graph-aware | 1/5 | 0.1111 | 0.3133 |
| Temporal-only vs Fused | 1/5 | 0.1111 | 0.5732 |
| Graph-only vs Graph-aware | 5/5 | 1.0000 | 0.9614 |
| Graph-only vs Fused | 3/5 | 0.4286 | 0.5459 |
| Graph-aware vs Fused | 3/5 | 0.4286 | 0.5652 |

These describe agreement between model rankings. They do not measure whether any selected process is malicious. The saved ground-truth report and evaluation_summary.json correctly mark M57-Jean as unlabeled.

The baseline output was fit on 48 process rows, including one untimestamped row, then aligned to 46 events without refitting. Table 7 discloses this. It is not a same-cohort fit comparison. The saved Table 7 CSV and report were regenerated in memory from local source and inputs and matched exactly. That confirms its arithmetic and formatting path, not the validity of its anomaly ranking.

## Fusion methodology consistency

There are at least two active fusion definitions:

1. src/evaluation/temporal_graph_fusion.py normalizes temporal and graph score vectors separately over the 46-event cohort and evaluates alpha values from 0 to 1.
2. src/evaluation/generate_table6.py and the helper used by src/evaluation/generate_table7.py combine raw anomaly scores with direct 0.5/0.5 weighted addition.

The saved Table 7 report explicitly states that its fused ranking uses raw scores. The saved fusion report describes normalized score fusion. Therefore Table 7's “Temporal + Graph fused” row is not the same scoring method as the normalized fusion experiment and does not give equal component influence unless score scales happen to match. Keep the two result families separate until the paper and tables identify the intended formula.

## Leakage and retrospective scope

The source and reports identify three limitations:

- events_next_10s/30s/60s incorporate observations after the current event.
- Graph degree, parent/child and artifact relationships use the full reconstructed graph.
- StandardScaler and fusion min-max normalization are fit across the entire case cohort.

These are future-context/full-cohort dependencies, not evidence of label leakage in M57 because M57 has no event labels. They prohibit a point-in-time or online detection interpretation. Isolation Forest models are fit and scored on the same case cohort; this is suitable for exploratory unsupervised ranking but does not provide held-out performance.

For MalMem, labels are not included in the 55 model features by source design, and exact duplicate feature vectors are grouped together in the local split. A read-only run of the current split helper on the local CSV produced 46,877 training rows and 11,719 test rows, with no exact feature-vector overlap. However, the helper groups by features rather than Filename, and 121 filenames occur in both partitions; 51.4% of test rows have a filename also represented in training. The split is not source-isolated and is not a strong generalization test for samples originating from the same source. The source does not stratify labels by group.

The unmerged graph-validation branch test expects 46,883 training rows, 11,713 test rows, accuracy 0.999915, precision 0.999831, recall 1.0, F1 0.999915, one false positive, and zero false negatives. The current local split helper on the available ignored dataset gives different row counts. The regression test was not run, and no classifier was fit during this audit. The discrepancy plus absent dataset version/hash means the saved Figure 13/Table 8 values are not reproducible evidence in the present repository state.

## MalMem artifact provenance and critical fallback

On the active branch, src/visualization/generate_figure13.py writes the four published-looking metrics as constants. results/MalMem2022/figure13_malmem_metrics.csv contains accuracy 0.9999146, precision 0.9998307, recall 1.0, and F1 0.9999153. It does not store model predictions, confusion matrix, split IDs, or a fitted-model manifest.

A model-backed generator, src/evaluation/generate_table8.py, exists only on fetched origin/feature/graph-validation and writes table8_malmem_evaluation.csv when run. That output is absent from the fetched branch tree. Its test hard-codes expected split counts and metrics, which differ from the local data split above. It has not been independently run here.

Separately, src/evaluation/ground_truth_evaluation.py has an unsafe fallback: if malmem_evaluation.csv is missing, it calls compute_supervised_metrics with y_pred_binary=y_true. This would evaluate labels against themselves. It must be removed or replaced with an explicit failure; it is not evidence for the Figure 13 result. The OpTC result row also sets suitable_for_supervised_evaluation to true while its own status says telemetry is awaiting ingestion.

## Cross-dataset evaluation

results/table8_cross_dataset_generalization.png labels a readiness matrix “Cross-Dataset Evaluation and Generalization.” It shows M57-Jean with no independent ground truth, MalMem2022 with 11,713 test samples and F1 0.999915, and OpTC as unavailable due to raw telemetry. It is not a cross-dataset test of a shared model: MalMem uses a separate RandomForestClassifier on tabular sample features; M57 uses unsupervised event scores; OpTC has no result. The title and metric column should be interpreted as readiness/coverage, not generalization performance.

The active branch has no Table 8 source or CSV. The fetched graph-validation branch supplies a model-backed MalMem Table 8 script but not a cross-dataset model evaluation. The remote HANDOVER claims additional source-grouped and strict-grouped scripts, but those paths are absent from its file tree.

## SHAP reproducibility and interpretation

Temporal SHAP refits a fixed Isolation Forest and uses permutation SHAP over all 46 scored events. The saved anomaly score/prediction/rank values are joined from temporal_anomalies.csv by event ID; the refitted score is not compared to those saved values. No explicit permutation seed or environment lock is visible in the source. The saved explanations are present, but exact attribution reproducibility was not verified.

Graph SHAP does refit the graph-aware Isolation Forest and checks recreated detector scores against graph_anomalies.csv to a tight tolerance. This is a useful score-reproduction guard. However, it passes the estimator to TreeExplainer while the anomaly score is the negated decision_function. The source comments say it explains raw tree output. Do not describe these values as an exact decomposition of the anomaly score until the target and additivity check are verified.

## Ablation and robustness evidence

The saved ablation report defines six experiments over the same 46 logical events and excludes identifiers/evidence metadata from model inputs. It reports no supervised classification metrics. Examples include 0/5 top-event overlap for E1 vs E2, 3/5 for E2 vs E3, and 4/5 for E4 vs E6. The report correctly treats these as model agreement and traceability, not ground-truth quality. One M57 cohort cannot establish external validity.

The Phase 10 saved report describes 56 model fits and 29,750 trees. It reports the alpha-local E5/E6 fusion as sensitive; its interpretation remains rank stability under selected parameter changes. Neither the ablation nor robustness fits were rerun during this audit. A saved report or artifact manifest is not a fresh independent reproduction.

## Runtime and memory result audit

The active branch has raw results/M57-Jean/table9_runtime_memory.csv and paper-ready results/M57-Jean/table9_paper_ready.csv. Values differ:

| Stage | Raw runtime CSV | Paper-ready CSV |
|---|---:|---:|
| Data normalization | 0.920 s | 1.072 s |
| Temporal feature engineering | 0.874 s | 0.877 s |
| Temporal anomaly detection | 3.503 s | 3.452 s |
| Knowledge graph construction | 1.633 s | 1.590 s |
| Graph anomaly detection | 3.304 s | 3.348 s |
| SHAP explanation | 153.152 s | 138.683 s |

No run IDs, repetition count, aggregation rule, or explanation for the paired values are recorded. Raw memory is 4.18 MB for all six rows. The profiler samples the stage process every 50 ms, omits joblib child processes, and can miss brief peaks. psutil is used by scripts/benchmark_table9.py but is absent from requirements.txt. The paper-ready table sets memory to N/R. The script omits timeline reconstruction, graph feature engineering, graph SHAP, attribution, fusion, and reporting; its SHAP stage is temporal only. The fetched graph-validation branch replaces this table family with N/A rows, so the branch history contains conflicting measurement claims.

## Paper consistency

No manuscript is present to compare with results. The active Table 7 and fusion reports are careful about proxy metrics, but other paper-facing artifacts are unsupported or incomplete: Figure 13 metrics are constants; Table 8 is a readiness matrix; runtime tables conflict; Figure 9 numbering is reused. A manuscript must not present M57 scores as accuracy or the MalMem sample F1 as evidence of temporal-graph cross-dataset transfer.

## Reproduction commands

Read-only arithmetic check for the active Table 7 result:

    python -c "import pandas as pd; from src.evaluation.generate_table7 import build_table7; saved=pd.read_csv('results/M57-Jean/table7_baseline_comparison.csv'); current=build_table7(); assert saved.astype(str).equals(current.astype(str))"

This check was executed in memory and passed. It does not fit a model or write a file.

Model comparison metrics can be recalculated from saved inputs with src.evaluation.model_comparison.load_and_compare_models, as performed in this audit. Re-running anomaly models, SHAP, ablation, robustness, or runtime is deferred; see CODEX_EXECUTION_PLAN.md. No tests were run.
