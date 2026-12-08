"""Ground-Truth Evaluation Module for ForensiXplain.

Executes reproducible evaluation protocol across available datasets (M57-Jean, MalMem2022, OpTC)
and outputs structured metric CSVs, comparative model summaries, JSON artifacts, and human-readable reports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.evaluation.dataset_label_mapping import (
    get_dataset_metadata,
)
from src.evaluation.model_comparison import load_and_compare_models
from src.visualization.generate_figure13 import load_verified_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_ground_truth_evaluation(
    dataset_name: str = "M57-Jean",
    results_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute end-to-end ground-truth and benchmark evaluation for a given dataset."""

    meta = get_dataset_metadata(dataset_name)

    if results_dir is None:
        target_dir = PROJECT_ROOT / "results" / dataset_name
    else:
        target_dir = results_dir

    target_dir.mkdir(parents=True, exist_ok=True)

    csv_output_path = target_dir / "ground_truth_evaluation.csv"
    comparison_output_path = target_dir / "model_comparison.csv"
    report_output_path = target_dir / "ground_truth_evaluation_report.txt"
    json_output_path = target_dir / "evaluation_summary.json"

    evaluation_summary: Dict[str, Any] = {
        "dataset_name": dataset_name,
        "has_ground_truth_labels": meta.has_ground_truth_labels,
        "label_meaning": meta.label_meaning,
        "unit_of_labeling": meta.unit_of_labeling,
        "mappable_to_logical_event_id": meta.mappable_to_logical_event_id,
        "timestamps_available": meta.timestamps_available,
        "process_ids_available": meta.process_ids_available,
        "graph_entities_available": meta.graph_entities_available,
        "suitable_for_supervised_evaluation": meta.suitable_for_supervised_evaluation,
        "notes": meta.notes,
    }

    report_lines: List[str] = [
        f"ForensiXplain Ground-Truth Evaluation Report — {dataset_name}",
        "=" * 65,
        f"Dataset: {meta.dataset_name}",
        f"Has Ground-Truth Labels: {meta.has_ground_truth_labels}",
        f"Label Meaning: {meta.label_meaning}",
        f"Unit of Labeling: {meta.unit_of_labeling}",
        f"Mappable to logical_event_id: {meta.mappable_to_logical_event_id}",
        f"Timestamps Available: {meta.timestamps_available}",
        f"Process IDs Available: {meta.process_ids_available}",
        f"Graph Entities Available: {meta.graph_entities_available}",
        f"Suitable for Supervised Ground-Truth Evaluation: {meta.suitable_for_supervised_evaluation}",
        f"Dataset Notes: {meta.notes}",
        "-" * 65,
    ]

    if dataset_name == "M57-Jean":
        # Unsupervised scenario evaluation. Keep inputs separate from the
        # destination so callers can write into a temporary directory.
        source_results_dir = PROJECT_ROOT / "results" / dataset_name
        temporal_path = source_results_dir / "temporal_anomalies.csv"
        graph_path = source_results_dir / "graph_anomalies.csv"
        fused_path = source_results_dir / "fused_anomalies.csv"

        comp_df, summary_df, comp_report = load_and_compare_models(
            temporal_path=temporal_path,
            graph_path=graph_path,
            fused_path=fused_path,
            dataset_name=dataset_name,
            join_key="logical_event_id",
            ground_truth_labels=None,
            k=5,
        )

        comp_df.to_csv(comparison_output_path, index=False)
        summary_df.to_csv(csv_output_path, index=False)

        report_lines.extend([
            "",
            "Retrospective Scope & Data Leakage Audit",
            "============================================================",
            "1. Temporal Lookahead Features: events_next_* local density features use post-event time window lookahead.",
            "2. Full-Graph Topology: Process degree, in-degree, out-degree, and child counts are computed from the full reconstructed graph.",
            "3. Global Score Normalization: Min-Max scaling uses complete cohort minimum and maximum anomaly scores across all scored events.",
            "4. Research Scope: Valid for post-mortem digital forensic timeline reconstruction. Must NOT be interpreted as causal detection, online detection, or real-time detection.",
            "------------------------------------------------------------",
            "",
        ])

        evaluation_summary["retrospective_scope_audit"] = {
            "temporal_lookahead": "events_next_* features use post-event lookahead windows",
            "full_graph_topology": "Graph degree and structure computed from full reconstructed execution graph",
            "global_normalization": "Min-Max normalization uses complete cohort global min/max",
            "valid_scope": "Post-mortem forensic timeline reconstruction",
            "prohibited_interpretations": ["causal detection", "online detection", "real-time detection"],
        }

        report_lines.append(comp_report)
        evaluation_summary["evaluation_results"] = comp_df.to_dict(orient="records")

    elif dataset_name == "MalMem2022":
        # Summarize only predictions validated against the dataset hash,
        # source-group split manifest, and exact held-out sample IDs.
        metric_df, details = load_verified_metrics()
        values = metric_df.set_index("metric")["value"]
        res_row = {
            "dataset": "MalMem2022",
            "evaluation_type": "Source-isolated held-out sample classification",
            "train_samples": details["train_samples"],
            "test_samples": details["test_samples"],
            "train_source_groups": details["train_source_groups"],
            "test_source_groups": details["test_source_groups"],
            "random_state": details["random_state"],
            "dataset_sha256": str(metric_df["dataset_sha256"].iloc[0]),
            "accuracy": float(values["Accuracy"]),
            "precision": float(values["Precision"]),
            "recall": float(values["Recall"]),
            "f1_score": float(values["F1"]),
            "true_negatives": details["tn"],
            "false_positives": details["fp"],
            "false_negatives": details["fn"],
            "true_positives": details["tp"],
        }
        result_frame = pd.DataFrame([res_row])
        result_frame.to_csv(csv_output_path, index=False)
        result_frame.to_csv(comparison_output_path, index=False)
        evaluation_summary["evaluation_results"] = [res_row]
        report_lines.append(
            "Calculated metrics from hash-verified, source-isolated held-out predictions."
        )

    elif dataset_name == "OpTC":
        optc_pdf = PROJECT_ROOT / "datasets" / "OpTC" / "OpTCRedTeamGroundTruth.pdf"
        report_lines.append(f"OpTC Ground-Truth PDF available: {optc_pdf.exists()}")
        report_lines.append(
            "DARPA OpTC host telemetry JSON files required for event-level logical_event_id mapping."
        )

        res_row = {
            "dataset": "OpTC",
            "ground_truth_doc": str(optc_pdf),
            "suitable_for_supervised_evaluation": meta.suitable_for_supervised_evaluation,
            "status": (
                "Ground-truth narrative available; event-level telemetry and "
                "label mapping are not ingested."
            ),
        }
        res_df = pd.DataFrame([res_row])
        res_df.to_csv(csv_output_path, index=False)
        res_df.to_csv(comparison_output_path, index=False)
        evaluation_summary["evaluation_results"] = [res_row]

    full_report = "\n".join(report_lines)
    with open(report_output_path, "w", encoding="utf-8") as f:
        f.write(full_report)

    with open(json_output_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, indent=2)

    return evaluation_summary


if __name__ == "__main__":
    summary = run_ground_truth_evaluation("M57-Jean")
    print(f"Completed ground-truth evaluation for M57-Jean.")
    print(f"Summary JSON generated at: results/M57-Jean/evaluation_summary.json")
