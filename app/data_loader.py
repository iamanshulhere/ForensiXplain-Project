"""Read-only loaders for the current ForensiXplain result schemas."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "M57-Jean"
NORMALIZED_DIR = PROJECT_ROOT / "data" / "normalized" / "M57-Jean"
MALMEM_PATH = PROJECT_ROOT / "datasets" / "MalMem2022" / "MalMem2022.csv"

RESULT_FILES = {
    "temporal_anomalies": "temporal_anomalies.csv",
    "graph_anomalies": "graph_anomalies.csv",
    "fused_anomalies": "fused_anomalies.csv",
    "temporal_shap": "temporal_shap_explanations.csv",
    "graph_shap": "graph_shap_explanations.csv",
    "temporal_evidence": "temporal_evidence_attribution.csv",
    "graph_evidence": "graph_evidence_attribution.csv",
    "temporal_explanations": "temporal_investigator_explanations.csv",
    "graph_explanations": "graph_investigator_explanations.csv",
}

SCORE_COLUMNS = {
    "Temporal": ("temporal_anomalies", "temporal_anomaly_score", "temporal_anomaly_rank"),
    "Graph-aware": ("graph_anomalies", "graph_anomaly_score", "graph_anomaly_rank"),
}


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV; missing files are empty, while malformed files are errors."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read result CSV {path}: {exc}") from exc


def load_m57_results(
    results_dir: str | Path = RESULTS_DIR,
    normalized_dir: str | Path = NORMALIZED_DIR,
) -> dict[str, pd.DataFrame]:
    results_dir = Path(results_dir)
    normalized_dir = Path(normalized_dir)
    results = {
        name: load_csv(results_dir / filename)
        for name, filename in RESULT_FILES.items()
    }
    results["timeline"] = load_csv(normalized_dir / "logical_timeline.csv")
    results["events"] = load_csv(normalized_dir / "events.csv")
    return results


def load_process_graph(normalized_dir: str | Path = NORMALIZED_DIR):
    graph_path = Path(normalized_dir) / "temporal_graph.graphml"
    if not graph_path.exists():
        return None
    try:
        return nx.read_graphml(graph_path)
    except (OSError, nx.NetworkXError, ValueError) as exc:
        raise ValueError(f"Could not read process graph {graph_path}: {exc}") from exc


def prepare_candidates(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return event candidates with detector identity and detector-local scores.

    Scores from different detectors are never compared or globally sorted.
    """
    frames = []
    for detector, (result_key, score_column, rank_column) in SCORE_COLUMNS.items():
        frame = results.get(result_key, pd.DataFrame())
        if frame.empty:
            continue
        required = {"logical_event_id", score_column}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"{detector} output is missing required columns: {sorted(missing)}"
            )
        if frame["logical_event_id"].isna().any() or frame["logical_event_id"].duplicated().any():
            raise ValueError(f"{detector} output has empty or duplicate event IDs")

        item = frame.copy()
        numeric_scores = pd.to_numeric(item[score_column], errors="coerce")
        if rank_column in item.columns:
            numeric_ranks = pd.to_numeric(item[rank_column], errors="coerce")
            scored_mask = numeric_ranks.notna()
        else:
            numeric_ranks = None
            scored_mask = pd.Series(True, index=item.index)
        if numeric_scores.loc[scored_mask].isna().any():
            raise ValueError(f"{detector} output has a missing scored anomaly value")
        item = item.loc[scored_mask].copy()
        item["score"] = numeric_scores.loc[scored_mask]
        if not np.isfinite(item["score"].to_numpy(dtype=float)).all():
            raise ValueError(f"{detector} output has non-finite anomaly scores")
        if rank_column in item.columns:
            item["rank"] = numeric_ranks.loc[scored_mask]
        else:
            item["rank"] = item["score"].rank(ascending=False, method="first")

        item["detector"] = detector
        if "temporal_predicted_anomaly" in item.columns:
            item["predicted_anomaly"] = item["temporal_predicted_anomaly"]
        elif "graph_predicted_anomaly" in item.columns:
            item["predicted_anomaly"] = item["graph_predicted_anomaly"]
        else:
            item["predicted_anomaly"] = pd.NA
        frames.append(item)

    if not frames:
        return pd.DataFrame(
            columns=["detector", "logical_event_id", "rank", "score", "predicted_anomaly"]
        )
    return pd.concat(frames, ignore_index=True, sort=False)


def rows_for_event(frame: pd.DataFrame, logical_event_id: str) -> pd.DataFrame:
    """Select rows only by the stable logical event key."""
    if frame is None or frame.empty or "logical_event_id" not in frame.columns:
        return pd.DataFrame()
    return frame.loc[
        frame["logical_event_id"].astype(str).eq(str(logical_event_id))
    ].copy()


def load_malmem_data():
    """Read MalMem data without training or claiming evaluation results."""
    if not MALMEM_PATH.exists():
        return None, None, None
    from src.data.malmem_data import load_malmem_data as project_loader

    return project_loader()
