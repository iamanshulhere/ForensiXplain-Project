# Remaining Work

This list reflects the verified state after the completion pass on 2026-12-09. Each item names the source files and evidence needed to finish it. No missing experimental values are estimated.

## P0 — Supply valid data and evidence provenance

### M57-Jean source inputs and traceability

- Provide the lawful source memory image or a versioned, checksummed extraction archive, plus the Volatility version, symbol-table source, commands, and extraction logs. Current inputs are ignored local files under `data/extracted/M57-Jean/memory/`; the original image is not present.
- Extend extraction/normalization for `netscan.csv` and `netstat.csv` if network evidence is in scope. Current normalizer is `src/normalization/memory_normalizer.py`.
- Add stable source artifact hashes and offsets/row IDs to `src/normalization/event_schema.py`, `src/normalization/memory_normalizer.py`, `src/explainability/temporal_evidence_attribution.py`, and `src/explainability/graph_evidence_attribution.py`.
- Review same-second/PID reuse collisions in `src/temporal/logical_timeline.py` and PID-only entity keys in `src/graph/temporal_graph.py`. If event IDs change, version and regenerate dependent attribution artifacts instead of rewriting historical outputs in place.
- Document the 1,607 untimestamped observations and clarify which can support graph evidence but not temporal scoring.

### MalMem2022 sample identity

- Obtain a dataset export that carries a distinct source/sample identifier for benign and malware records, or a source mapping supplied by the dataset provider. Current ignored CSV SHA-256: `cc7a637a174ffe797e0af0375bce3c09561f0dc8b8115c0a6292718034f5012a`.
- The local export stores `Filename=Benign` for all 29,298 benign records. `src/data/malmem_data.py` therefore rejects source-isolated splitting. Do not relax this check or train on a row split to manufacture independent metrics.
- Once valid source IDs exist, create a deterministic split manifest and saved held-out predictions, then run the guarded summarizer `src/visualization/generate_figure13.py`. Its required inputs are `results/MalMem2022/malmem_test_predictions.csv` and `results/MalMem2022/malmem_split_manifest.json`; the manifest must include dataset SHA-256, split seed, grouping column, train/test source IDs, and train/test sample IDs.
- Keep the existing Figure 13 CSV/PNG as historical artifacts until a verified replacement is reviewed. The current generator fails before writing when inputs are missing.

### OpTC telemetry

- Obtain the matching host telemetry and source metadata for the local ground-truth PDF, normalize the relevant records, and create reviewed event-level label mappings.
- Relevant code: `src/normalization/`, `src/evaluation/dataset_label_mapping.py`, and `src/evaluation/ground_truth_evaluation.py`.
- Keep supervised readiness false until telemetry and label mapping cover the evaluated cohort.

## P1 — Resolve research protocol inconsistencies

### Fusion, baseline, and interpretation

- Choose whether the primary table uses the raw-score or cohort-normalized fusion definition. Current raw-score helpers are `src/evaluation/generate_table6.py` and `src/evaluation/generate_table7.py`; controlled normalized fusion is in `src/evaluation/temporal_graph_fusion.py` and saved `results/M57-Jean/fused_anomalies.csv`.
- Align model labels, input model families, score equation, cohort, alpha, tie rules, flags, reports, and tests. Do not overwrite validated output files without retaining their prior provenance.
- Refit or explicitly qualify the baseline in `src/anomaly/isolation_forest.py` and `src/evaluation/generate_table7.py`; the saved baseline fit includes an extra untimestamped row compared with the 46-event comparison cohort.
- No labels exist for M57-Jean. Fusion can be discussed as ranking agreement/stability only; whether it improves forensic utility remains unmeasured.

### SHAP target and evidence claims

- `src/explainability/graph_shap.py` must either attribute the exact `-decision_function` score or name its current raw tree-output target and validate that target. Add a reconstruction test before generating replacement SHAP files or Figure 9.
- Add a fixed seed and documented background policy to `src/explainability/temporal_shap.py`; verify its refitted score vector against `results/M57-Jean/temporal_anomalies.csv` before writing new explanations.
- Figure 9 mean-absolute values currently reproduce from `results/M57-Jean/graph_shap_explanations.csv`. Keep the three reported values tied to that artifact and disclose the unresolved explanation target.

### Source-of-truth branch and pipeline

- Reconcile `main` (12 commits ahead of `origin/main`), `feature/table7-baseline-comparison`, and `origin/feature/graph-validation` before publishing. Do not merge the branch histories wholesale.
- Consolidate duplicate temporal feature writers `src/temporal/temporal_features.py` and `src/anomaly/temporal_features.py`, then reconcile evidence/explanation variants.
- Add one configurable runner that produces a run manifest with Git SHA, input hashes, tool/dependency versions, parameters, seeds, row IDs, and output hashes. Current checked-out branch has no single command that rebuilds all saved outputs.

## P2 — Runtime, interface, and paper readiness

### Runtime and memory

- Replace or repair `scripts/benchmark_table9.py` and `scripts/prepare_table9.py`: measure ingestion, timeline reconstruction, temporal features/scoring, graph construction/features/scoring, fusion, total runtime, and process-tree peak memory.
- Add stage output freshness checks, fail the run on any stage error, capture hardware/software/data sizes, repeat from a clean case copy, and derive both raw and paper-ready tables from the same run records.
- `psutil` is now listed in `requirements.txt`; the current profiler still samples only the parent process at 50 ms and saved raw/paper tables disagree. No new runtime values were measured.

### Dashboard

- `app/app.py` and `app/data_loader.py` now load current artifacts and link by event ID. Extend `tests/test_dashboard_app.py` with interactions for candidate selection, graph neighborhood rendering, missing evidence, and current fusion columns.
- Do not add a MalMem train/evaluate button until a source-isolated split is available. Current dashboard deliberately reports the blocker.

### Manuscript and dependencies

- No manuscript `.tex`, `.docx`, `.pdf`, or equivalent is present. After data and method decisions are complete, prepare the results interpretation, baseline/ablation/robustness discussion, cross-dataset scope, SHAP examples, runtime analysis, limitations, and conclusion from verified outputs only.
- `requirements.txt` is not pinned. Create and validate a Python/dependency lock file for a clean environment; record operating system and supported Python version.
- Reconcile figure numbering and captions, particularly the two Figure 9 assets and the Table 8 readiness graphic. Do not caption readiness as cross-dataset model generalization.

## Commands for the current checkout

Validated automated test command:

```powershell
python -m pytest -q
```

Launch the read-only dashboard:

```powershell
streamlit run app/app.py
```

The component pipeline is listed in `README.md`. Those commands write to current `data/` and `results/` paths; use a copy or back up artifacts before running. `python -m src.evaluation.phase10_robustness` and the existing runtime/SHAP scripts are comparatively expensive and were not run during completion. The MalMem Figure 13 script should fail until its verified prediction and split-manifest inputs exist.
