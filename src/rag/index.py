"""A brute-force vector index: every passage's embedding in one matrix, searched with a dot product.

At a few hundred passages a full scan takes well under a millisecond, so an approximate index
(FAISS, HNSW) would only add a dependency. Revisit past ~100k passages.

The index is cached in data/rag/ with a fingerprint of the corpus text and the model name, and
rebuilt automatically when either changes.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rag.chunk import CORPUS_DIR, ROOT, Chunk, load_corpus
from rag.embed import Embedder

INDEX_DIR = ROOT / "data" / "rag"


@dataclass
class Hit:
    score: float  # cosine similarity, -1..1
    chunk: Chunk


def fingerprint(chunks: list[Chunk], model_name: str) -> str:
    h = hashlib.sha256(model_name.encode())
    for c in chunks:
        h.update(c.id.encode() + b"\0" + c.text.encode() + b"\0")
    return h.hexdigest()


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, model_name: str):
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.chunks = chunks
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.model_name = model_name
        self.fingerprint = fingerprint(chunks, model_name)

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "Index":
        vectors = embedder.encode([c.text for c in chunks]) if chunks else np.zeros((0, 1))
        return cls(chunks, vectors, embedder.name)

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[Hit]:
        if not self.chunks:
            return []
        scores = self.vectors @ np.asarray(query_vector, dtype=np.float32).reshape(-1)
        top = np.argsort(-scores, kind="stable")[:k]  # stable: ties keep corpus order
        return [Hit(float(scores[i]), self.chunks[i]) for i in top]

    def save(self, index_dir: Path = INDEX_DIR) -> None:
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "vectors.npy", self.vectors)
        meta = {
            "model": self.model_name,
            "fingerprint": self.fingerprint,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        (index_dir / "chunks.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR) -> "Index":
        index_dir = Path(index_dir)
        meta = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return cls(chunks, np.load(index_dir / "vectors.npy"), meta["model"])


def load_or_build(
    embedder: Embedder,
    corpus_dir: Path = CORPUS_DIR,
    index_dir: Path = INDEX_DIR,
    rebuild: bool = False,
) -> tuple[Index, bool]:
    """Return (index, rebuilt). Reuses the cached index if the corpus and model are unchanged."""
    chunks = load_corpus(corpus_dir)
    if not rebuild and (Path(index_dir) / "chunks.json").exists():
        cached = Index.load(index_dir)
        if cached.fingerprint == fingerprint(chunks, embedder.name):
            return cached, False
    index = Index.build(chunks, embedder)
    index.save(index_dir)
    return index, True
