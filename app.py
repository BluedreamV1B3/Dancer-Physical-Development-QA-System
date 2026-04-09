"""
CRUM-RAG: Streamlit interface for interactive dance instruction generation.
"""

from __future__ import annotations

import streamlit as st

from config import GRAPH_STORE_PATH, RESOLVED_EMBEDDING_BACKEND, RESOLVED_GENERATOR_BACKEND
from graph_store import build_local_graph_store, load_graph_store
from rag.pipeline import run_query

st.set_page_config(page_title="CRUM-RAG", page_icon=":robot_face:", layout="wide")
st.title("CRUM-RAG: Cognitive Dance Instruction Generator")
st.markdown(
    "Generate motor-skill dance instructions in three cognitive formats: "
    "**Images**, **Rules**, **Analogies**"
)


@st.cache_resource
def ensure_graph_store() -> dict:
    return load_graph_store()


def _display_result(result: dict):
    st.markdown("### Instruction")
    st.write(result.get("instruction", "No instruction generated."))

    markers = result.get("cognitive_markers", [])
    if markers:
        st.markdown("### Cognitive Markers")
        st.write(", ".join(markers))

    complexity = result.get("complexity_estimate", {})
    if complexity:
        st.markdown("### Complexity Estimate")
        st.json(complexity)

    chunks = result.get("retrieved_chunks", [])
    if chunks:
        with st.expander(f"Retrieved Sources ({len(chunks)} chunks)"):
            for chunk in chunks:
                st.markdown(
                    f"**[{chunk['node_type']}]** {chunk.get('name', '')} "
                    f"(score: {chunk['score']:.4f})"
                )
                st.caption(chunk["text"][:300])
                st.divider()

    with st.expander("Raw JSON Output"):
        st.json(result)


graph_store = ensure_graph_store()

st.sidebar.header("Settings")
st.sidebar.caption(f"Graph store: `{GRAPH_STORE_PATH}`")
st.sidebar.caption(f"Embeddings: `{RESOLVED_EMBEDDING_BACKEND}`")
st.sidebar.caption(f"Generation: `{RESOLVED_GENERATOR_BACKEND}`")

if st.sidebar.button("Rebuild Local Graph"):
    build_local_graph_store(GRAPH_STORE_PATH)
    st.cache_resource.clear()
    graph_store = ensure_graph_store()
    st.sidebar.success("Graph store rebuilt.")

mode = st.sidebar.radio("Instruction Mode", ["images", "rules", "analogies"], index=1)
learner_level = st.sidebar.radio("Learner Level", ["novice", "intermediate"], index=0)
run_all = st.sidebar.checkbox("Run All Modes (side-by-side)")

st.caption(
    f"Loaded {sum(len(nodes) for nodes in graph_store['nodes'].values())} nodes from the local graph store."
)

query = st.text_input(
    "Enter your dance query:",
    placeholder="e.g., How do I perform a Dimestop?",
)

if st.button("Generate Instruction", type="primary") and query:
    if run_all:
        cols = st.columns(3)
        for index, selected_mode in enumerate(["images", "rules", "analogies"]):
            with cols[index]:
                st.subheader(selected_mode.title())
                with st.spinner(f"Generating {selected_mode}..."):
                    result = run_query(query, selected_mode, learner_level=learner_level)
                _display_result(result)
    else:
        with st.spinner(f"Generating {mode} instruction..."):
            result = run_query(query, mode, learner_level=learner_level)
        _display_result(result)
