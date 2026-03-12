import json

from src.retrieval.embedder import HashingEmbedder
from src.retrieval.vector_store import VectorStore


def _sample_chunks():
    return [
        {
            "chunk_id": "c0",
            "doc_id": "d0",
            "ticker": "MSFT",
            "company": "Microsoft",
            "doc_type": "10-Q",
            "date": "2025",
            "title": "q2",
            "section": "results",
            "text": "Intelligent Cloud revenue increased 18% driven by Azure AI workloads.",
        },
        {
            "chunk_id": "c1",
            "doc_id": "d1",
            "ticker": "MSFT",
            "company": "Microsoft",
            "doc_type": "10-Q",
            "date": "2025",
            "title": "q2",
            "section": "returns",
            "text": "The company repurchased stock and paid dividends during the quarter.",
        },
    ]


def test_vector_store_query_ranks_relevant_chunk():
    store = VectorStore(embedder=HashingEmbedder(dim=256))
    store.build(_sample_chunks())
    results = store.query("What drove Azure AI growth?", top_k=1, filters={"ticker": "MSFT"})

    assert len(results) == 1
    assert results[0].chunk_id == "c0"
    assert results[0].score > 0


def test_vector_store_save_load_round_trip(tmp_path):
    store = VectorStore(embedder=HashingEmbedder(dim=128))
    chunks = _sample_chunks()
    store.build(chunks)
    store.save(str(tmp_path))

    loaded = VectorStore.load(str(tmp_path), embedder=HashingEmbedder(dim=128))
    assert loaded.size == len(chunks)
    assert loaded.embeddings.shape[0] == len(chunks)

    with open(tmp_path / "chunks.json", "r", encoding="utf-8") as f:
        raw = json.load(f)
    assert raw[0]["chunk_id"] == "c0"
