from typing import List
from src.ingestion.schemas import Document, Chunk

def split_text_into_word_chunks(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0
    
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

        start = end - overlap
    return chunks

def chunk_document(document: Document, chunk_size: int = 300, overlap: int = 50) -> List[Chunk]:
    text_chunks = split_text_into_word_chunks(document.text, chunk_size=chunk_size, overlap=overlap)

    chunks: List[Chunk] = []
    for i, text in enumerate(text_chunks):
        chunk = Chunk(
            chunk_id=f"{document.doc_id}_chunk_{i:03d}",
            doc_id=document.doc_id,
            ticker=document.ticker,
            company=document.company,
            doc_type=document.doc_type,
            date=document.date,
            title=document.title,
            section="unknown",
            text=text,
        )
        chunks.append(chunk)
    return chunks