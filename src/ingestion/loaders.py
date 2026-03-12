from pathlib import Path
from typing import List
from src.ingestion.schemas import Document


def load_txt(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def infer_doc_metadata(path: Path) -> dict:
    stem = path.stem.lower()

    ticker = path.parent.name.upper()
    company = ticker

    doc_type = "unknown"
    if "10k" in stem or "annual" in stem:
        doc_type = "10-K"
    elif "10q" in stem or "quarter" in stem:
        doc_type = "10-Q"
    elif "earnings" in stem or "transcript" in stem or "call" in stem:
        doc_type = "Earnings Call"

    parts = stem.split("_")
    date = "unknown"
    for part in parts:
        if len(part) == 4 and part.isdigit():
            date = part

    return {
        "ticker": ticker,
        "company": company,
        "doc_type": doc_type,
        "date": date,
        "title": path.stem,
    }


def load_company_documents(company_dir: str) -> List[Document]:
    company_path = Path(company_dir)
    documents: List[Document] = []

    for path in sorted(company_path.glob("*.txt")):
        text = load_txt(path)
        meta = infer_doc_metadata(path)

        doc = Document(
            doc_id=path.stem,
            ticker=meta["ticker"],
            company=meta["company"],
            doc_type=meta["doc_type"],
            date=meta["date"],
            title=meta["title"],
            source_path=str(path),
            text=text,
        )
        documents.append(doc)

    return documents