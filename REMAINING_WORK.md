# Remaining Work

Priority order is based on correctness and research risk. The paths below refer to the checked-out branch unless a branch-qualified path is given.

## P0 — Fix invalid evaluation paths before publishing metrics

1. Remove label-copy fallback in src/evaluation/ground_truth_evaluation.py. If MalMem evaluation output is absent, fail with an actionable error or call the real train/evaluate workflow. Never pass y_true as y_pred_binary.
2. Correct OpTC metadata output in src/evaluation/ground_truth_evaluation.py and src/evaluation/dataset_label_mapping.py. Do not mark event-level evaluation suitable while telemetry and label mapping are absent.
3. Rebuild MalMem evaluation around source-isolated groups in src/data/malmem_data.py. Group by specimen/source Filename and ensure identical feature vectors cannot cross partitions. Record dataset checksum/version, split IDs, class counts, confusion matrix, and predictions. Review the fetched source at origin/feature/graph-validation:src/evaluation/generate_table8.py and remove stale expected-count assumptions in its test.
4. Reconcile the current MalMem outputs: results/MalMem2022/figure13_malmem_metrics.csv and PNG are generated from constants in src/visualization/generate_figure13.py. Produce outputs only from the model-backed evaluation and preserve run metadata. Do not label these as temporal/graph performance.
5. Define the paper's fusion method and update src/evaluation/temporal_graph_fusion.py, src/evaluation/generate_table6.py, src/evaluation/generate_table7.py, tests/test_temporal_graph_fusion.py, and tests/test_table7_baseline_comparison.py so one documented formula is used. If normalization is intended, Table 7 must use normalized score columns, not raw score averages.

Acceptance: no evaluation path can emit supervised metrics from true labels copied as predictions; MalMem metrics trace to held-out model predictions and source-isolated data; Table 6/Table 7/fusion reports agree on formula and cohort.

## P1 — Establish one reproducible source branch and pipeline

1. Decide whether local main at 925bad6 is the publication base and whether its 12 commits ahead of origin/main are intended. Keep PR target/base history explicit.
2. Merge/rebase only reviewed work from integration/all-features, feature/table7-baseline-comparison, origin/feature/graph-validation, feature/forensic-regression-tests, and feature/streamlit-dashboard. Do not merge or discard experiment artifacts wholesale.
3. Consolidate the competing temporal feature modules. Choose one owner for data/features/M57-Jean/temporal_features.csv and add an explicit compatibility path for the legacy model.
4. Consolidate the duplicate evidence and explanation modules after comparing output schemas: src/explainability/evidence_attribution.py, temporal_evidence_attribution.py, graph_evidence_attribution.py, graph_only_evidence_attribution.py, and the corresponding explanation generators.
5. Integrate the current branch's Table 7, ablation, and Phase 10 stages into the canonical runner. Current main's run_pipeline.py does not include these experiments; the checked-out Table 7 branch does not contain run_pipeline.py.
6. Add a machine-readable run manifest with Git SHA, Python/package versions, input hashes, feature list, model parameters, seeds, row IDs, timestamps, output hashes, and commands.

Acceptance: one documented clean-checkout command rebuilds the stated outputs without ambiguous duplicate writers; all required inputs are available or explicitly provisioned.

## P1 — Lock down data and evidence provenance

- Document how Volatility outputs are generated from the M57 memory image; provide a lawful reproducible input source or a versioned, checksummed archive. Current data/extracted/M57-Jean/memory is ignored and no original memory image is present.
- Add normalization for supported extracted network artifacts or document why netscan/netstat are intentionally excluded. Source: src/normalization/memory_normalizer.py.
- Add source-artifact hashes and row/offset references to event evidence. Source: src/normalization/event_schema.py and src/explainability/temporal_evidence_attribution.py / graph_evidence_attribution.py.
- Resolve PID reuse and same-second event ID collision handling in src/temporal/logical_timeline.py and src/graph/temporal_graph.py.
- Clarify which of the 1,607 untimestamped M57 records can contribute to graph features and why they cannot be temporally scored.

Acceptance: an investigator can trace each output claim to a stable original input reference; timestamp uncertainty and exclusions are visible.

## P2 — Validate feature semantics, baseline, and SHAP

- For temporal features, label future-window features as retrospective or replace them with past-only features for any point-in-time experiment. Source: src/temporal/temporal_features.py.
- Refit baseline comparisons on an identical event cohort, or clearly separate model training and ranking cohorts. Sources: src/anomaly/isolation_forest.py and src/evaluation/generate_table7.py.
- Check the graph_node_available condition, PID join uniqueness, and graph feature aggregation in src/anomaly/graph_features.py.
- Add temporal Isolation Forest and temporal SHAP regression tests. Sources: src/anomaly/temporal_isolation_forest.py and src/explainability/temporal_shap.py.
- Make temporal SHAP deterministic and verify its refitted score vector against temporal_anomalies.csv. Define a fixed background cohort.
- For graph SHAP, explain the exact anomaly-score function or relabel plots/tables to identify the raw tree output target. Add a check that SHAP values reconstruct the documented target.
- Pin requirements and record versions; requirements.txt is currently unpinned.

Acceptance: detector inputs and explanation target are explicit; ranking claims can be regenerated with deterministic outputs.

## P2 — Replace the runtime table with a full benchmark

Replace scripts/benchmark_table9.py and scripts/prepare_table9.py with a benchmark that runs one coherent pipeline and validates fresh outputs between stages. Measure normalization, timeline reconstruction, temporal features, temporal detection, graph construction, graph features, graph detection, temporal and graph SHAP, evidence attribution, fusion, and report generation. Capture child-process memory or use a process-tree measurement, record dependencies/hardware, and repeat runs with a documented summary statistic.

Existing table9_runtime_memory.csv, table9_paper_ready.csv, and fetched results/M57-Jean/table9_runtime_scalability.csv must remain identified as separate historical artifacts until their provenance is resolved.

Acceptance: raw run-level measurements and a paper-ready summary agree, include run count and hardware/software, and have validated stage boundaries. Do not substitute estimates for missing values.

## P2 — Repair and verify the dashboard

Review feature/streamlit-dashboard:app/app.py and app/data_loader.py. Map the current temporal_anomalies.csv, temporal_shap_explanations.csv, temporal_evidence_attribution.csv, and investigator outputs explicitly. Keep temporal and graph score rankings separate unless a validated normalization and fusion method is selected. Add tests for mixed schemas and missing outputs.

Acceptance: each displayed candidate's score, model, event ID, explanation, and evidence trace to the same row/model output. Dashboard training is clearly separate from viewing saved M57 case results.

## P3 — Complete cross-dataset evaluation

- Treat MalMem as a separate sample-level task with source-isolated holdout.
- Obtain and ingest OpTC telemetry and implement event-level ground-truth mapping before calculating supervised metrics.
- Do not claim transfer or generalization until the same defined model/feature pipeline is evaluated on compatible datasets or the claim is narrowed.
- Replace the current Table 8 readiness image with a source-generated table/figure whose metric labels state dataset unit and evaluation type.

Relevant paths: src/data/malmem_data.py, src/models/malmem_model.py, src/models/malmem_evaluation.py, src/evaluation/dataset_label_mapping.py, src/evaluation/ground_truth_evaluation.py, and fetched origin/feature/graph-validation:docs/phase11_multidataset_readiness.md.

Acceptance: dataset-level task definitions, labels, splits, metric units, and limitations are explicit and reproducible.

## P3 — Write the paper only after results are frozen

There is no paper manuscript now. Once the method/results are selected, add paper-level discussion of the M57 proxy baseline comparisons, ablation, Phase 10 sensitivity, MalMem's separate sample classification, OpTC limitations, SHAP target and examples, runtime validity, limitations, and conclusion. Cite the exact generated artifacts and avoid describing rankings as accuracy.

## Commands for future reproduction

The current checked-out branch has no one-command pipeline. Current local main has run_pipeline.py, but it is not in the Table 7 checkout. Commands below are source-derived regeneration commands; they were not executed here and most overwrite results. Use them only after the branch and artifact plan is reviewed.

On local main at 925bad6, the core pipeline entry point is:

    python run_pipeline.py

It does not run Table 7, the ablation, or Phase 10. The Table 7 branch's component order is:

    python src/normalization/memory_normalizer.py
    python src/timeline/timeline_builder.py
    python src/temporal/logical_timeline.py
    python src/temporal/temporal_features.py
    python src/anomaly/temporal_isolation_forest.py
    python src/explainability/temporal_shap.py
    python src/explainability/temporal_evidence_attribution.py
    python src/graph/temporal_graph.py
    python src/anomaly/graph_features.py
    python src/anomaly/graph_isolation_forest.py
    python src/explainability/graph_shap.py
    python src/explainability/graph_evidence_attribution.py
    python src/explainability/graph_explanation_generator.py

The temporal evidence and investigator stages are:

    python src/explainability/temporal_evidence_attribution.py
    python src/explainability/temporal_explanation_generator.py

The separate legacy process baseline uses:

    python src/anomaly/features.py
    python src/anomaly/isolation_forest.py

Evaluation outputs on the Table 7 branch are generated by:

    python -m src.evaluation.generate_table6
    python -m src.evaluation.generate_table7
    python -m src.evaluation.temporal_graph_fusion
    python -m src.evaluation.ablation_study
    python -m src.evaluation.phase10_robustness
    python -m src.evaluation.ground_truth_evaluation

The ground-truth module's direct entry point runs M57-Jean only. Do not call its MalMem fallback until corrected. The Phase 10 command performs dozens of model fits. SHAP and runtime are slow.

The model-backed MalMem generator exists only on the fetched graph-validation branch:

    python -m src.evaluation.generate_table8

It trains a 200-tree RandomForest on the local ignored dataset and overwrites a result CSV. Do not treat the existing Figure 13 constants as an equivalent run.

The current runtime scripts are:

    python scripts/benchmark_table9.py
    python scripts/prepare_table9.py

They overwrite runtime artifacts, include incomplete stages, and currently produce inconsistent paper-ready values. Do not use their output in a paper until the profiler and methodology are repaired.

Test commands for after review, not run during this audit:

    python -m pytest -q
    python -m pytest tests/test_temporal_graph_fusion.py -q
    python -m pytest tests/test_ablation_study.py tests/test_phase10_robustness.py -q
    python -m pytest tests/test_malmem_data.py tests/test_malmem_model.py tests/test_malmem_evaluation.py -q

The test-table8 branch test trains MalMem and assumes fixed sample counts; do not run it until the local dataset version and split design are confirmed.
