import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import RetrievedChunk
from src.tools.fund_analysis import get_fundamental_snapshot
from src.tools.tech_analysis import get_technical_snapshot


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "what",
    "which",
    "with",
}

FUNDAMENTAL_KEYWORDS = {
    "fundamental",
    "valuation",
    "balance sheet",
    "cash flow",
    "income statement",
    "margin",
    "roe",
    "roa",
    "pe",
    "ev",
    "fcf",
    "debt",
}

TECHNICAL_KEYWORDS = {
    "technical",
    "chart",
    "trend",
    "rsi",
    "moving average",
    "ma50",
    "ma200",
    "momentum",
    "volatility",
    "volume",
}


@dataclass
class Citation:
    index: int
    chunk_id: str
    title: str
    doc_type: str
    date: str
    score: float
    snippet: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QAResult:
    question: str
    answer: str
    ticker: str
    citations: List[Citation]
    retrieved_chunks: List[Dict[str, Any]]
    tool_outputs: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["citations"] = [c.to_dict() for c in self.citations]
        return payload


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9$%\.]+", text.lower())


def _keyword_overlap_score(sentence: str, query_tokens: List[str]) -> int:
    s_tokens = set(_tokenize(sentence))
    return sum(1 for t in query_tokens if t in s_tokens)


def _best_sentence(chunk_text: str, query_tokens: List[str]) -> str:
    sentence_candidates = re.split(r"(?<=[.!?])\s+", chunk_text.strip())
    sentence_candidates = [s.strip() for s in sentence_candidates if s.strip()]
    if not sentence_candidates:
        return chunk_text[:240].strip()

    scored = sorted(
        sentence_candidates,
        key=lambda s: _keyword_overlap_score(s, query_tokens),
        reverse=True,
    )
    best = scored[0]
    if len(best) > 260:
        return best[:257].rstrip() + "..."
    return best


def _question_requests_fundamentals(question: str) -> bool:
    q = question.lower()
    return any(k in q for k in FUNDAMENTAL_KEYWORDS)


def _question_requests_technicals(question: str) -> bool:
    q = question.lower()
    return any(k in q for k in TECHNICAL_KEYWORDS)


def _format_fundamental_summary(snapshot: Dict[str, Any]) -> str:
    m = snapshot.get("metrics", {})
    bits = []
    if m.get("market_cap") is not None:
        bits.append(f"Market cap={m['market_cap']:.0f}")
    if m.get("operating_margin") is not None:
        bits.append(f"Operating margin={m['operating_margin'] * 100:.1f}%")
    if m.get("net_margin") is not None:
        bits.append(f"Net margin={m['net_margin'] * 100:.1f}%")
    if m.get("fcf_yield") is not None:
        bits.append(f"FCF yield={m['fcf_yield'] * 100:.2f}%")
    if not bits:
        return "Fundamental tool executed, but key metrics were unavailable."
    return "Fundamental snapshot: " + "; ".join(bits) + "."


def _format_technical_summary(snapshot: Dict[str, Any]) -> str:
    scalars = snapshot.get("scalars", {})
    regime = snapshot.get("regime", {})
    bits = []
    close = scalars.get("close")
    rsi = scalars.get("rsi14")
    if close is not None:
        bits.append(f"Close={close:.2f}")
    if rsi is not None:
        bits.append(f"RSI14={rsi:.1f}")
    if regime.get("trend"):
        bits.append(regime["trend"])
    if not bits:
        return "Technical tool executed, but key indicators were unavailable."
    return "Technical snapshot: " + "; ".join(bits) + "."


class FinancialRAGPipeline:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    def _run_tools(self, question: str, ticker: str) -> Dict[str, Any]:
        outputs: Dict[str, Any] = {}

        if _question_requests_fundamentals(question):
            try:
                snap = get_fundamental_snapshot(ticker)
                outputs["fundamental"] = {
                    "summary": _format_fundamental_summary(snap),
                    "raw": snap,
                }
            except Exception as exc:
                outputs["fundamental"] = {"error": str(exc)}

        if _question_requests_technicals(question):
            try:
                snap = get_technical_snapshot(ticker)
                outputs["technical"] = {
                    "summary": _format_technical_summary(snap),
                    "raw": snap,
                }
            except Exception as exc:
                outputs["technical"] = {"error": str(exc)}

        return outputs

    def _build_citations(self, retrieved: List[RetrievedChunk]) -> List[Citation]:
        citations: List[Citation] = []
        for i, rc in enumerate(retrieved, start=1):
            citations.append(
                Citation(
                    index=i,
                    chunk_id=rc.chunk_id,
                    title=rc.title,
                    doc_type=rc.doc_type,
                    date=rc.date,
                    score=rc.score,
                    snippet=(rc.text[:220].strip() + "...") if len(rc.text) > 220 else rc.text.strip(),
                )
            )
        return citations

    def _synthesize_answer(
        self,
        question: str,
        retrieved: List[RetrievedChunk],
        citations: List[Citation],
        tool_outputs: Dict[str, Any],
    ) -> str:
        if not retrieved:
            base_answer = "I could not find supporting documents in the current index."
        else:
            q_tokens = [t for t in _tokenize(question) if t not in STOPWORDS]
            statements: List[str] = []
            for c in citations[:3]:
                chunk = retrieved[c.index - 1]
                best = _best_sentence(chunk.text, q_tokens)
                statements.append(f"{best} [{c.index}]")
            base_answer = " ".join(statements)

        tool_lines: List[str] = []
        if "fundamental" in tool_outputs:
            if "summary" in tool_outputs["fundamental"]:
                tool_lines.append(tool_outputs["fundamental"]["summary"])
            else:
                tool_lines.append(f"Fundamental tool error: {tool_outputs['fundamental'].get('error', 'unknown')}.")
        if "technical" in tool_outputs:
            if "summary" in tool_outputs["technical"]:
                tool_lines.append(tool_outputs["technical"]["summary"])
            else:
                tool_lines.append(f"Technical tool error: {tool_outputs['technical'].get('error', 'unknown')}.")

        if tool_lines:
            return base_answer + "\n\n" + "\n".join(tool_lines)
        return base_answer

    def ask(
        self,
        question: str,
        ticker: str = "MSFT",
        top_k: int = 4,
        use_tools: bool = True,
    ) -> QAResult:
        retrieved = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            filters={"ticker": ticker.upper()},
        )
        citations = self._build_citations(retrieved)
        tool_outputs = self._run_tools(question, ticker.upper()) if use_tools else {}

        answer = self._synthesize_answer(
            question=question,
            retrieved=retrieved,
            citations=citations,
            tool_outputs=tool_outputs,
        )

        return QAResult(
            question=question,
            answer=answer,
            ticker=ticker.upper(),
            citations=citations,
            retrieved_chunks=[r.to_dict() for r in retrieved],
            tool_outputs=tool_outputs,
        )

    def compare_modes(
        self,
        question: str,
        ticker: str = "MSFT",
        top_k: int = 4,
    ) -> Dict[str, Dict[str, Any]]:
        rag_only = self.ask(question=question, ticker=ticker, top_k=top_k, use_tools=False)
        rag_plus_tools = self.ask(question=question, ticker=ticker, top_k=top_k, use_tools=True)
        return {
            "rag_only": rag_only.to_dict(),
            "rag_plus_tools": rag_plus_tools.to_dict(),
        }
