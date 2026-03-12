from dataclasses import dataclass, asdict
from statistics import mean
from typing import Any, Dict, List

from src.core.pipeline import FinancialRAGPipeline


@dataclass
class EvaluationRow:
    id: str
    question: str
    ticker: str
    expected_keywords: List[str]
    rag_only_score: float
    rag_plus_tools_score: float
    rag_only_citations: int
    rag_plus_tools_citations: int
    winner: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _keyword_coverage(text: str, keywords: List[str]) -> float:
    if not keywords:
        return 0.0
    t = text.lower()
    hits = sum(1 for k in keywords if k.lower() in t)
    return hits / len(keywords)


def _score(answer: str, retrieved_text: str, citation_count: int, expected_keywords: List[str]) -> float:
    answer_cov = _keyword_coverage(answer, expected_keywords)
    retrieval_cov = _keyword_coverage(retrieved_text, expected_keywords)
    citation_score = 1.0 if citation_count > 0 else 0.0
    return 0.5 * answer_cov + 0.35 * retrieval_cov + 0.15 * citation_score


def evaluate_question_set(
    pipeline: FinancialRAGPipeline,
    benchmark: List[Dict[str, Any]],
    top_k: int = 4,
) -> Dict[str, Any]:
    rows: List[EvaluationRow] = []

    for item in benchmark:
        q_id = item.get("id", "")
        question = item.get("question", "")
        ticker = item.get("ticker", "MSFT")
        expected_keywords = item.get("expected_keywords", [])

        rag_only = pipeline.ask(question=question, ticker=ticker, top_k=top_k, use_tools=False).to_dict()
        rag_plus_tools = pipeline.ask(question=question, ticker=ticker, top_k=top_k, use_tools=True).to_dict()

        rag_only_retrieved_text = " ".join(c["text"] for c in rag_only.get("retrieved_chunks", []))
        rag_plus_retrieved_text = " ".join(c["text"] for c in rag_plus_tools.get("retrieved_chunks", []))

        rag_only_score = _score(
            answer=rag_only.get("answer", ""),
            retrieved_text=rag_only_retrieved_text,
            citation_count=len(rag_only.get("citations", [])),
            expected_keywords=expected_keywords,
        )
        rag_plus_score = _score(
            answer=rag_plus_tools.get("answer", ""),
            retrieved_text=rag_plus_retrieved_text,
            citation_count=len(rag_plus_tools.get("citations", [])),
            expected_keywords=expected_keywords,
        )

        if rag_plus_score > rag_only_score:
            winner = "rag_plus_tools"
        elif rag_plus_score < rag_only_score:
            winner = "rag_only"
        else:
            winner = "tie"

        rows.append(
            EvaluationRow(
                id=q_id,
                question=question,
                ticker=ticker,
                expected_keywords=expected_keywords,
                rag_only_score=rag_only_score,
                rag_plus_tools_score=rag_plus_score,
                rag_only_citations=len(rag_only.get("citations", [])),
                rag_plus_tools_citations=len(rag_plus_tools.get("citations", [])),
                winner=winner,
            )
        )

    rag_only_mean = mean(r.rag_only_score for r in rows) if rows else 0.0
    rag_plus_mean = mean(r.rag_plus_tools_score for r in rows) if rows else 0.0

    wins = {
        "rag_only": sum(1 for r in rows if r.winner == "rag_only"),
        "rag_plus_tools": sum(1 for r in rows if r.winner == "rag_plus_tools"),
        "tie": sum(1 for r in rows if r.winner == "tie"),
    }

    return {
        "summary": {
            "num_questions": len(rows),
            "rag_only_mean_score": rag_only_mean,
            "rag_plus_tools_mean_score": rag_plus_mean,
            "wins": wins,
        },
        "rows": [r.to_dict() for r in rows],
    }
