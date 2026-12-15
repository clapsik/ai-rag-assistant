# -*- coding: utf-8 -*-
"""Эмбеддинги для RAG. Модель all-MiniLM-L6-v2 (384 размерности, офлайн)."""

from __future__ import annotations

from pathlib import Path
from typing import List

from config import EMBEDDING_MODEL_NAME

_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        _MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _MODEL


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Возвращает векторы для списка строк."""
    model = _get_model()
    vectors = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(text: str) -> List[float]:
    """Вектор для одного запроса."""
    return embed_texts([text])[0]
