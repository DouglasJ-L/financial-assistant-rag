from src.ingestion.chunker import chunk_document, split_text_into_word_chunks
from src.ingestion.schemas import Document


def test_split_text_into_word_chunks_overlap():
    text = " ".join([f"w{i}" for i in range(25)])
    chunks = split_text_into_word_chunks(text, chunk_size=10, overlap=2)

    assert len(chunks) >= 3
    assert chunks[0].split()[0] == "w0"
    assert chunks[1].split()[0] == "w8"


def test_chunk_document_builds_metadata():
    doc = Document(
        doc_id="doc1",
        ticker="MSFT",
        company="Microsoft",
        doc_type="10-Q",
        date="2025",
        title="msft_q",
        source_path="x",
        text="one two three four five six seven eight nine ten",
    )
    chunks = chunk_document(doc, chunk_size=4, overlap=1)
    assert len(chunks) >= 2
    assert chunks[0].doc_id == "doc1"
    assert chunks[0].ticker == "MSFT"
