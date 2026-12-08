# ForensiXplain

**ForensiXplain: An Explainable Timeline Reconstruction and Anomaly Detection Framework for Digital Forensic Investigations** is a research prototype for converting extracted memory-forensics observations into timelines and process graphs, ranking unusual events, and linking selected events to evidence records.

The project is not yet ready for a research submission. The M57-Jean workflow has saved outputs and automated tests, but its anomaly scores are unsupervised, MalMem source-isolated evaluation is blocked by missing sample identifiers, OpTC telemetry is absent, runtime measurements are incomplete, and there is no manuscript in the repository.

## Current implementation

- M57-Jean normalization for pre-extracted Volatility CSVs: `pslist`, `pstree`, `cmdline`, `dlllist`, and `malfind`.
- Timestamped and logical timeline construction, temporal features, Isolation Forest scoring, process graph construction, graph features, and graph-aware anomaly scores.
- Temporal and graph SHAP exports, evidence attribution, investigator explanations, baseline comparison, fusion, ablation, and robustness analysis code.
- A read-only Streamlit investigator dashboard for the current event-level outputs.
- Automated tests for data handling, score reproduction, fusion behavior, evaluation safeguards, output schemas, and dashboard startup.

The normalizer does not currently ingest the extracted `netscan.csv` or `netstat.csv` files. It accepts pre-extracted UTF-16 CSV files; it does not acquire or parse a raw memory image.

## Research interpretation

### M57-Jean

M57-Jean has no verified event-level anomaly labels in this repository. The 47 logical events and their anomaly scores are an unsupervised retrospective case analysis. Temporal features include future-window context; graph features use the complete reconstructed graph; some fusion experiments normalize scores over the full cohort. These outputs do not establish classification accuracy, causality, online detection, or malicious intent.

### MalMem2022

MalMem2022 is a separate sample-level classification dataset; its labels do not map to M57 logical events. The local CSV has 58,596 rows and 55 numeric features. In this copy, all 29,298 benign rows use the same generic `Filename` value, so the code refuses to create a source-isolated train/test split. Do not report held-out accuracy, precision, recall, or F1 from this copy until valid sample/source identifiers and a split manifest are available.

The committed Figure 13 metrics are historical artifacts, not verified model output. The current Figure 13 generator requires saved test predictions and a source-group split manifest and fails without them.

### OpTC

The repository has the Red Team ground-truth PDF but no host telemetry or event-level label mapping. Supervised evaluation is not ready.

## Setup

The test environment used Python 3.12.7. `requirements.txt` lists dependencies but does not pin their versions, so it is not a lockfile.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Datasets and extracted evidence are intentionally excluded from Git. For local M57 processing, place the supported Volatility CSV outputs under `data/extracted/M57-Jean/memory/`. For MalMem, place the dataset at `datasets/MalMem2022/MalMem2022.csv`. Do not commit source datasets, memory images, telemetry, credentials, or private case material.

The local MalMem file used in this execution had SHA-256 `cc7a637a174ffe797e0af0375bce3c09561f0dc8b8115c0a6292718034f5012a`. Because it is ignored by Git, a clean clone will not have this data.

## Tests and dashboard

Run the complete suite:

```powershell
python -m pytest -q
```

Launch the investigator dashboard:

```powershell
streamlit run app/app.py
```

The dashboard reads saved outputs; it does not train models or regenerate figures. Temporal and graph scores are ranked within their own detector because their scales differ. Candidate explanations and evidence are joined by `logical_event_id`. MalMem metrics are not displayed when a defensible source-isolated split cannot be created.

## Reproducing M57 outputs

The following commands run the implemented stages in order. They write to the repository's existing `data/` and `results/` locations; use a clean copy or back up current outputs before rerunning them.

```powershell
python -m src.normalization.memory_normalizer
python -m src.timeline.timeline_builder
python -m src.temporal.logical_timeline
python -m src.temporal.temporal_features
python -m src.anomaly.temporal_isolation_forest
python -m src.graph.temporal_graph
python -m src.anomaly.graph_features
python -m src.anomaly.graph_isolation_forest
python -m src.explainability.temporal_shap
python -m src.explainability.graph_shap
python -m src.explainability.temporal_evidence_attribution
python -m src.explainability.graph_evidence_attribution
python -m src.explainability.temporal_explanation_generator
python -m src.explainability.graph_explanation_generator
```

Evaluation entry points on this branch include:

```powershell
python -m src.evaluation.generate_table6
python -m src.evaluation.generate_table7
python -m src.evaluation.ground_truth_evaluation
python -m src.evaluation.ablation_study
python -m src.evaluation.phase10_robustness
```

`phase10_robustness` performs a parameter sensitivity sweep. The existing Table 9 benchmark is incomplete and its saved raw and paper-ready tables disagree; do not cite its current measurements as final results. The MalMem Figure 13 generator is expected to stop until verified held-out predictions and a split manifest exist.

## Fusion and explanation files

The repository contains more than one fusion experiment. Table 6 and Table 7 use an existing raw-score combination; the controlled fusion artifacts use normalized temporal and graph-only scores over a shared cohort and include alpha values 0, 0.25, 0.5, 0.75, and 1. They answer different ranking questions and should not be described as a single identical model.

Figure 9 global importance is calculated from `results/M57-Jean/graph_shap_explanations.csv`. The current saved output reproduces mean absolute values of 0.2772395530 for `process_changed`, 0.2068992228 for `command_line_count`, and 0.1888982366 for `child_count`. Graph SHAP's attribution target still needs alignment with the exact anomaly score before claiming the values explain the reported decision score.

## Reproduction and limitations documents

- [Implementation status](IMPLEMENTATION_STATUS.md)
- [Research validation report](RESEARCH_VALIDATION_REPORT.md)
- [Remaining work](REMAINING_WORK.md)
- [Branch audit](BRANCH_AUDIT.md)
- [Final completion report](FINAL_COMPLETION_REPORT.md)

Treat anomaly scores and SHAP contributions as investigative leads. Confirm conclusions against the source evidence and preserve the limitations documented in the research validation report.
