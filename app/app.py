"""Streamlit investigator view for saved ForensiXplain artifacts."""

from __future__ import annotations

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

if __package__:
    from .data_loader import (
        load_m57_results,
        load_malmem_data,
        load_process_graph,
        prepare_candidates,
        rows_for_event,
    )
else:
    # Streamlit executes this file as a script; its directory may shadow the
    # ``app`` package, so resolve the loader as a sibling module in that mode.
    from data_loader import (
        load_m57_results,
        load_malmem_data,
        load_process_graph,
        prepare_candidates,
        rows_for_event,
    )
from src.data.malmem_data import split_malmem_data


st.set_page_config(
    page_title="ForensiXplain Investigator Console",
    page_icon="🔎",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _cached_results():
    return load_m57_results()


@st.cache_resource(show_spinner=False)
def _cached_graph():
    return load_process_graph()


def _display(frame: pd.DataFrame, message: str = "No matching records are available."):
    if frame is None or frame.empty:
        st.info(message)
    else:
        st.dataframe(frame, use_container_width=True, hide_index=True)


def _render_graph(graph):
    if graph is None:
        st.info("No saved GraphML process graph is available for this case.")
        return
    st.caption(
        f"{graph.number_of_nodes():,} nodes · {graph.number_of_edges():,} relationships"
    )
    if graph.number_of_nodes() == 0:
        st.info("The saved graph is empty.")
        return

    node_ids = [str(node) for node in graph.nodes]
    labels = {
        str(node): str(attrs.get("label") or attrs.get("name") or node)
        for node, attrs in graph.nodes(data=True)
    }
    selected = st.selectbox(
        "Inspect a process or evidence node",
        node_ids,
        format_func=lambda node: f"{labels.get(node, node)} [{node}]",
    )
    original = next(node for node in graph.nodes if str(node) == selected)
    st.json({str(key): str(value) for key, value in graph.nodes[original].items()})

    neighbors = {selected}
    edge_rows = []
    for source, target, attrs in graph.edges(data=True):
        source_id, target_id = str(source), str(target)
        if source_id == selected or target_id == selected:
            neighbors.update((source_id, target_id))
            edge_rows.append(
                {"source": source_id, "target": target_id, **dict(attrs)}
            )
    _display(pd.DataFrame(edge_rows), "The selected node has no linked relationships.")

    local_graph = nx.Graph()
    local_graph.add_nodes_from(neighbors)
    local_graph.add_edges_from(
        (row["source"], row["target"]) for row in edge_rows
    )
    if local_graph.number_of_nodes() < 2:
        return
    positions = nx.spring_layout(local_graph, seed=42)
    edge_x, edge_y = [], []
    for source, target in local_graph.edges:
        edge_x.extend((positions[source][0], positions[target][0], None))
        edge_y.extend((positions[source][1], positions[target][1], None))
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(x=edge_x, y=edge_y, mode="lines", hoverinfo="none", name="Edges")
    )
    figure.add_trace(
        go.Scatter(
            x=[positions[node][0] for node in local_graph.nodes],
            y=[positions[node][1] for node in local_graph.nodes],
            mode="markers+text",
            text=[labels.get(node, node) for node in local_graph.nodes],
            textposition="top center",
            hovertext=list(local_graph.nodes),
            hoverinfo="text",
            name="Nodes",
        )
    )
    figure.update_layout(height=480, showlegend=False, xaxis_visible=False, yaxis_visible=False)
    st.plotly_chart(figure, use_container_width=True)
    st.caption("This is the selected node and its immediate neighborhood.")


def main():
    st.title("ForensiXplain")
    st.caption(
        "Investigator console · retrospective M57-Jean outputs · "
        "anomaly candidates are leads for review, not confirmed malicious activity"
    )

    try:
        results = _cached_results()
        graph = _cached_graph()
        candidates = prepare_candidates(results)
    except (OSError, ValueError) as exc:
        st.error(f"Could not load investigation artifacts: {exc}")
        return

    overview, candidate_tab, timeline_tab, graph_tab, fusion_tab, evidence_tab, malmem_tab = st.tabs(
        [
            "Overview",
            "Anomaly candidates",
            "Timeline",
            "Process graph",
            "Fusion",
            "Evidence and explanations",
            "MalMem2022",
        ]
    )

    with overview:
        st.subheader("Available case artifacts")
        metrics = st.columns(4)
        metrics[0].metric("Logical timeline", f"{len(results['timeline']):,}")
        metrics[1].metric("Temporal rows", f"{len(results['temporal_anomalies']):,}")
        metrics[2].metric("Graph rows", f"{len(results['graph_anomalies']):,}")
        metrics[3].metric(
            "Process graph nodes", f"{graph.number_of_nodes():,}" if graph is not None else "Unavailable"
        )
        available = pd.DataFrame(
            [
                {"artifact": name, "rows": len(frame), "status": "available" if not frame.empty else "missing/empty"}
                for name, frame in results.items()
            ]
        )
        _display(available)

    with candidate_tab:
        st.subheader("Detector-specific anomaly candidates")
        st.caption(
            "Ranks and scores are compared only within a detector. Temporal and graph score scales differ."
        )
        if candidates.empty:
            _display(candidates)
        else:
            detectors = sorted(candidates["detector"].unique())
            detector = st.selectbox("Detector", detectors)
            selected_rows = candidates.loc[candidates["detector"].eq(detector)].copy()
            selected_rows = selected_rows.sort_values(
                ["rank", "logical_event_id"], kind="mergesort"
            )
            _display(
                selected_rows[
                    [column for column in (
                        "rank", "logical_event_id", "process", "process_id", "timestamp", "score", "predicted_anomaly"
                    ) if column in selected_rows.columns]
                ]
            )
            event_id = st.selectbox(
                "Select a logical event",
                selected_rows["logical_event_id"].astype(str).tolist(),
            )
            st.session_state["selected_event_id"] = event_id
            st.session_state["selected_detector"] = detector

    with timeline_tab:
        st.subheader("Reconstructed logical timeline")
        timeline = results["timeline"]
        if timeline.empty:
            _display(timeline, "The normalized logical timeline is not present.")
        else:
            query = st.text_input("Search timeline fields", key="timeline_search")
            view = timeline.copy()
            if "timestamp" in view.columns:
                view["timestamp"] = pd.to_datetime(view["timestamp"], errors="coerce", utc=True)
                view = view.sort_values("timestamp", na_position="last")
            if query:
                mask = view.astype(str).apply(
                    lambda column: column.str.contains(query, case=False, na=False)
                ).any(axis=1)
                view = view.loc[mask]
            _display(view)

    with graph_tab:
        st.subheader("Process graph")
        _render_graph(graph)

    with fusion_tab:
        st.subheader("Saved temporal and graph-only fusion")
        st.caption(
            "The saved alpha=0.50 output uses cohort-normalized component scores and a shared 46-event retrospective cohort."
        )
        fused = results["fused_anomalies"]
        columns = [
            column for column in (
                "logical_event_id", "process", "normalized_temporal_score",
                "normalized_graph_score", "alpha", "fusion_score_alpha_0_50",
                "fusion_rank_alpha_0_50", "fusion_predicted_anomaly_alpha_0_50",
            ) if column in fused.columns
        ]
        _display(fused[columns] if columns else fused)

    with evidence_tab:
        st.subheader("Event-specific evidence and explanations")
        event_ids = candidates["logical_event_id"].astype(str).unique().tolist() if not candidates.empty else []
        if not event_ids:
            st.info("No event-level anomaly candidates are available to link.")
        else:
            default_event = st.session_state.get("selected_event_id", event_ids[0])
            default_index = event_ids.index(default_event) if default_event in event_ids else 0
            event_id = st.selectbox("Logical event ID", event_ids, index=default_index, key="evidence_event_id")
            selected_detector = st.session_state.get("selected_detector", "Temporal")
            evidence_key = "graph_evidence" if selected_detector == "Graph-aware" else "temporal_evidence"
            explanation_key = "graph_explanations" if selected_detector == "Graph-aware" else "temporal_explanations"
            shap_key = "graph_shap" if selected_detector == "Graph-aware" else "temporal_shap"
            for key, title in (
                (explanation_key, "Investigator explanation"),
                (shap_key, "SHAP contributions"),
                (evidence_key, "Evidence attribution"),
            ):
                st.markdown(f"#### {title}")
                _display(rows_for_event(results[key], event_id))

    with malmem_tab:
        st.subheader("MalMem2022 sample-level data")
        try:
            malmem = load_malmem_data()
        except (OSError, ValueError) as exc:
            st.info(f"MalMem2022 data could not be loaded: {exc}")
        else:
            if malmem is None:
                st.info("MalMem2022 CSV is not present in this checkout.")
            else:
                features, target, metadata = malmem
                st.write(f"{len(features):,} rows · {features.shape[1]} numeric features")
                _display(target.value_counts().rename_axis("Class").reset_index(name="samples"))
                try:
                    split_malmem_data(test_size=0.2, random_state=42)
                except ValueError as exc:
                    st.warning(f"No supervised metrics are run: {exc}")
                else:
                    st.info(
                        "A deterministic source-isolated split is available. "
                        "This dashboard still does not train or report a classifier."
                    )
                with st.expander("Preview local feature and metadata rows"):
                    _display(pd.concat([metadata.head(10), target.head(10)], axis=1))


if __name__ == "__main__":
    main()
