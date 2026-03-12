from src.core.pipeline import FinancialRAGPipeline
from src.evaluation.evaluator import evaluate_question_set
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
            "text": "Intelligent Cloud grew 18% with strong Azure AI demand.",
        }
    ]
    store = VectorStore(embedder=HashingEmbedder(dim=128))
    store.build(chunks)
    retriever = Retriever(store, default_top_k=1)
    return FinancialRAGPipeline(retriever)


def test_evaluate_question_set_outputs_summary():
    pipeline = _pipeline()
    benchmark = [
        {
            "id": "q1",
            "question": "What drove cloud growth?",
            "ticker": "MSFT",
            "expected_keywords": ["Intelligent Cloud", "Azure", "18%"],
        }
    ]

    out = evaluate_question_set(pipeline=pipeline, benchmark=benchmark, top_k=1)
    assert out["summary"]["num_questions"] == 1
    assert "rag_only_mean_score" in out["summary"]
    assert "rag_plus_tools_mean_score" in out["summary"]
    assert len(out["rows"]) == 1
