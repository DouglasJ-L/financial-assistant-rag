import json
import os
import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.pipeline import FinancialRAGPipeline
from src.retrieval.embedder import HashingEmbedder
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore


def build_pipeline(index_dir: str, dim: int, top_k: int) -> FinancialRAGPipeline:
    store = VectorStore.load(index_dir=index_dir, embedder=HashingEmbedder(dim=dim))
    retriever = Retriever(store, default_top_k=top_k)
    return FinancialRAGPipeline(retriever)


st.set_page_config(page_title="Financial RAG Assistant", layout="wide")
st.title("Financial RAG Assistant")
st.caption("Citation-grounded QA with optional technical/fundamental tool calls.")

with st.sidebar:
    st.header("Settings")
    index_dir = st.text_input("Index directory", value="data/index")
    dim = st.number_input("Embedding dimension", min_value=64, max_value=4096, value=768, step=64)
    top_k = st.slider("Top K retrieval", min_value=1, max_value=10, value=4)
    ticker = st.text_input("Ticker", value="MSFT").upper()
    use_tools = st.checkbox("Enable tool-calling", value=True)
    compare_mode = st.checkbox("Comparison mode (RAG vs RAG+Tools)", value=False)

index_exists = Path(index_dir, "embeddings.npy").exists() and Path(index_dir, "chunks.json").exists()
if not index_exists:
    st.warning(f"Index not found at `{index_dir}`. Run `python scripts/ingest_documents.py` first.")

question = st.text_area(
    "Question",
    value="What drove Intelligent Cloud growth in the latest quarter?",
    height=120,
)

if st.button("Run Query", type="primary", disabled=not index_exists):
    try:
        pipeline = build_pipeline(index_dir=index_dir, dim=int(dim), top_k=top_k)
        if compare_mode:
            result = pipeline.compare_modes(question=question, ticker=ticker, top_k=top_k)
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("RAG Only")
                st.write(result["rag_only"]["answer"])
                st.json(result["rag_only"]["citations"])
            with col2:
                st.subheader("RAG + Tools")
                st.write(result["rag_plus_tools"]["answer"])
                st.json(result["rag_plus_tools"]["tool_outputs"])
                st.json(result["rag_plus_tools"]["citations"])
        else:
            result = pipeline.ask(
                question=question,
                ticker=ticker,
                top_k=top_k,
                use_tools=use_tools,
            ).to_dict()
            st.subheader("Answer")
            st.write(result["answer"])

            st.subheader("Citations")
            for c in result["citations"]:
                st.markdown(
                    f"- [{c['index']}] `{c['title']}` ({c['doc_type']}, {c['date']}) "
                    f"score={c['score']:.3f}\n\n  {c['snippet']}"
                )

            if result["tool_outputs"]:
                st.subheader("Tool Outputs")
                st.code(json.dumps(result["tool_outputs"], indent=2, ensure_ascii=False), language="json")
    except Exception as exc:
        st.error(f"Query failed: {exc}")
