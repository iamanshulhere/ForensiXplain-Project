import networkx as nx
import pandas as pd
import pytest

from app import data_loader


def test_load_csv_reads_current_data_and_missing_files_are_empty(tmp_path):
    source = tmp_path / "valid.csv"
    pd.DataFrame({"logical_event_id": ["E1"]}).to_csv(source, index=False)

    assert data_loader.load_csv(source)["logical_event_id"].tolist() == ["E1"]
    assert data_loader.load_csv(tmp_path / "missing.csv").empty


def test_load_csv_reports_malformed_existing_file(tmp_path):
    source = tmp_path / "malformed.csv"
    source.write_text('a,b\n"unterminated', encoding="utf-8")

    with pytest.raises(ValueError, match="Could not read result CSV"):
        data_loader.load_csv(source)


def test_load_m57_results_uses_event_level_artifact_names(tmp_path):
    results_dir = tmp_path / "results"
    normalized_dir = tmp_path / "normalized"
    results_dir.mkdir()
    normalized_dir.mkdir()
    pd.DataFrame(
        {"logical_event_id": ["E1"], "temporal_anomaly_score": [0.5]}
    ).to_csv(results_dir / "temporal_anomalies.csv", index=False)
    pd.DataFrame({"logical_event_id": ["E1"]}).to_csv(
        normalized_dir / "logical_timeline.csv", index=False
    )

    loaded = data_loader.load_m57_results(results_dir, normalized_dir)

    assert loaded["temporal_anomalies"].shape[0] == 1
    assert loaded["timeline"].shape[0] == 1
    assert loaded["temporal_shap"].empty
    assert loaded["fused_anomalies"].empty


def test_candidates_keep_detector_score_semantics_and_skip_unscored_events():
    results = {
        "temporal_anomalies": pd.DataFrame(
            {
                "logical_event_id": ["E1", "E2"],
                "process_id": [4, 4],
                "temporal_anomaly_score": [0.8, 0.0],
                "temporal_anomaly_rank": [1, None],
                "temporal_predicted_anomaly": [True, False],
            }
        ),
        "graph_anomalies": pd.DataFrame(
            {
                "logical_event_id": ["E1", "E2"],
                "process_id": [4, 4],
                "graph_anomaly_score": [0.2, 0.9],
                "graph_anomaly_rank": [2, 1],
                "graph_predicted_anomaly": [False, True],
            }
        ),
    }

    candidates = data_loader.prepare_candidates(results)

    assert set(candidates["detector"]) == {"Temporal", "Graph-aware"}
    assert len(candidates.loc[candidates["detector"].eq("Temporal")]) == 1
    temporal = candidates.loc[candidates["detector"].eq("Temporal")].iloc[0]
    assert temporal["logical_event_id"] == "E1"
    assert temporal["score"] == 0.8


def test_event_explanation_join_uses_logical_event_id_not_pid():
    frame = pd.DataFrame(
        {"logical_event_id": ["E1", "E2"], "process_id": [4, 4], "value": [10, 20]}
    )
    matched = data_loader.rows_for_event(frame, "E2")

    assert matched["value"].tolist() == [20]


def test_load_process_graph_reads_graphml(tmp_path):
    graph = nx.MultiDiGraph()
    graph.add_node("p1", type="process")
    graph.add_node("p2", type="process")
    graph.add_edge("p1", "p2", type="parent_of")
    nx.write_graphml(graph, tmp_path / "temporal_graph.graphml")

    loaded = data_loader.load_process_graph(tmp_path)

    assert loaded is not None
    assert loaded.number_of_nodes() == 2
    assert loaded.number_of_edges() == 1
