# -*- coding: utf-8 -*-
"""Локальное векторное хранилище на базе FAISS (без сервера, полностью офлайн)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import faiss  # type: ignore
import numpy as np  # type: ignore

from config import VECTOR_DB_DIR, EMBEDDING_DIMENSION
from embeddings import embed_texts, embed_query

_INDEX_PATH = VECTOR_DB_DIR / "index.faiss"
_META_PATH = VECTOR_DB_DIR / "metadata.json"


class VectorStore:
    def __init__(self):
        self.index = faiss.IndexFlatL2(EMBEDDING_DIMENSION)
        self.metadata: List[dict] = []  # по одномуdict на вектор: {"source":..., "chunk":..., "text":...}

    def add(self, texts: List[str], metadatas: List[dict]) -> None:
        vectors = embed_texts(texts)
        arr = np.array(vectors, dtype="float32")
        self.index.add(arr)
        self.metadata.extend(metadatas)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[dict, float]]:
        if self.index.ntotal == 0:
            return []
        q = embed_query(query)
        q_arr = np.array([q], dtype="float32")
        distances, indices = self.index.search(q_arr, min(top_k, self.index.ntotal))
        results: List[Tuple[dict, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.metadata[int(idx)], float(dist)))
        return results

    def save(self) -> None:
        VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(_INDEX_PATH))
        with open(_META_PATH, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    def load(self) -> bool:
        if not _INDEX_PATH.exists() or not _META_PATH.exists():
            return False
        self.index = faiss.read_index(str(_INDEX_PATH))
        with open(_META_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        return True

    def clear(self) -> None:
        self.index = faiss.IndexFlatL2(EMBEDDING_DIMENSION)
        self.metadata = []
        if _INDEX_PATH.exists():
            _INDEX_PATH.unlink()
        if _META_PATH.exists():
            _META_PATH.unlink()

    @property
    def size(self) -> int:
        return self.index.ntotal


# Глобальный экземпляр
store = VectorStore()
