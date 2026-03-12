from dataclasses import dataclass, asdict
from typing import Dict, Any


@dataclass
class Document:
    doc_id: str
    ticker: str
    company: str
    doc_type: str
    date: str
    title: str
    source_path: str
    text: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    ticker: str
    company: str
    doc_type: str
    date: str
    title: str
    section: str
    text: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)