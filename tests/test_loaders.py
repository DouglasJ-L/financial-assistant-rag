from src.ingestion.loaders import infer_doc_metadata, load_company_documents


def test_load_company_documents_reads_msft_samples():
    docs = load_company_documents("data/raw/msft")
    assert len(docs) >= 1
    assert docs[0].ticker == "MSFT"
    assert docs[0].doc_id
    assert docs[0].text


def test_infer_doc_metadata_detects_doc_type():
    from pathlib import Path

    meta_10k = infer_doc_metadata(Path("data/raw/msft/msft_2025_10k.txt"))
    meta_10q = infer_doc_metadata(Path("data/raw/msft/msft_2025_q1_10q.txt"))
    meta_call = infer_doc_metadata(Path("data/raw/msft/msft_2025_q2_earnings_call.txt"))

    assert meta_10k["doc_type"] == "10-K"
    assert meta_10q["doc_type"] == "10-Q"
    assert meta_call["doc_type"] == "Earnings Call"
