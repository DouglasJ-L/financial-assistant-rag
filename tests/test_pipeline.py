from src.core.pipeline import FinancialRAGPipeline
from src.retrieval.embedder import HashingEmbedder
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore


def _pipeline():
    chunks = [
        {
            "chunk_id": "c0",
            "doc_id": "d0",
            "ticker": "MSFT",
            "company": "Microsoft",
            "doc_type": "10-Q",
            "date": "2025",
            "title": "msft_q2",
            "section": "results",
            "text": "Intelligent Cloud remained the primary growth driver with Azure demand increasing.",
        },
        {
            "chunk_id": "c1",
            "doc_id": "d1",
            "ticker": "MSFT",
            "company": "Microsoft",
            "doc_type": "Earnings Call",
            "date": "2025",
            "title": "msft_call",
            "section": "qna",
            "text": "Management described broad-based demand for AI infrastructure across enterprises.",
        },
    ]
    store = VectorStore(embedder=HashingEmbedder(dim=256))
    store.build(chunks)
    retriever = Retriever(store, default_top_k=2)
    return FinancialRAGPipeline(retriever)


def test_pipeline_returns_citations_and_answer_markers():
    pipeline = _pipeline()
    result = pipeline.ask(
        question="What drove Intelligent Cloud growth?",
        ticker="MSFT",
        top_k=2,
        use_tools=False,
    )

    assert len(result.citations) > 0
    assert "[1]" in result.answer
    assert result.citations[0].chunk_id == "c0"


def test_pipeline_compare_modes_structure():
    pipeline = _pipeline()
    out = pipeline.compare_modes(question="How strong is AI demand?", ticker="MSFT", top_k=2)

    assert "rag_only" in out
    assert "rag_plus_tools" in out
    assert "answer" in out["rag_only"]
    assert "citations" in out["rag_plus_tools"]


def test_pipeline_tool_calling(monkeypatch):
    pipeline = _pipeline()

    import src.core.pipeline as pipeline_module

    monkeypatch.setattr(
        pipeline_module,
        "get_fundamental_snapshot",
        lambda ticker: {
            "metrics": {
                "market_cap": 1000000000.0,
                "operating_margin": 0.32,
                "net_margin": 0.25,
                "fcf_yield": 0.03,
            }
        },
    )
    monkeypatch.setattr(
        pipeline_module,
        "get_technical_snapshot",
        lambda ticker: {
            "scalars": {"close": 100.0, "rsi14": 61.2},
            "regime": {"trend": "Bullish trend"},
        },
    )

    result = pipeline.ask(
        question="Give me technical and valuation view",
        ticker="MSFT",
        top_k=2,
        use_tools=True,
    )

    assert "fundamental" in result.tool_outputs
    assert "technical" in result.tool_outputs
    assert "Fundamental snapshot" in result.answer
    assert "Technical snapshot" in result.answer
