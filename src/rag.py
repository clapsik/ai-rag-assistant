# -*- coding: utf-8 -*-
"""Конвейер RAG: загрузка документов, разбиение, индексация, поиск, генерация."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, SYSTEM_PROMPT
from llm import LocalLLM
from vectorstore import store


def chunk_text(text: str, source: str) -> List[Tuple[str, dict]]:
    """Режет текст на чанки с перекрытием. Возвращает список (текст, метаданные)."""
    chunks: List[Tuple[str, dict]] = []
    text = text.strip()
    if not text:
        return chunks

    start = 0
    idx = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        piece = text[start:end]
        meta = {"source": source, "chunk": idx}
        chunks.append((piece, meta))
        idx += 1
        if end >= len(text):
            break
        start = end - CHUNK_OVERLAP
        if start < 0:
            start = 0
    return chunks


def ingest_path(path: Path) -> int:
    """Добавляет файлы из папки или отдельный файл в векторное хранилище."""
    files: List[Path] = []
    if path.is_file():
        files = [path]
    elif path.is_dir():
        # Поддерживаемые расширения
        allowed = {".txt", ".md", ".py", ".sql", ".json", ".csv", ".log"}
        files = sorted([p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in allowed])
    else:
        raise FileNotFoundError(f"Путь не найден: {path}")

    all_chunks: List[str] = []
    all_meta: List[dict] = []

    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] не удалось прочитать {f}: {exc}")
            continue
        chunks = chunk_text(text, source=str(f))
        for piece, meta in chunks:
            all_chunks.append(piece)
            all_meta.append(meta)

    if all_chunks:
        store.add(all_chunks, all_meta)
        store.save()
    return len(all_chunks)


def retrieve(query: str, top_k: int = TOP_K) -> List[Tuple[dict, float]]:
    """Извлекает релевантные фрагменты по запросу."""
    return store.search(query, top_k=top_k)


def build_context(results: List[Tuple[dict, float]]) -> str:
    if not results:
        return "(контекст не найден)"
    parts = []
    for meta, dist in results:
        parts.append(f"[источник: {meta['source']}, фрагмент {meta['chunk']}]\n{meta.get('text','')}")
    return "\n\n---\n\n".join(parts)


def ask(query: str, model_path=None, top_k: int = TOP_K) -> str:
    """Задаёт вопрос с использованием RAG."""
    llm = LocalLLM(model_path=model_path)
    results = retrieve(query, top_k=top_k)
    context = build_context(results)
    system_prompt = SYSTEM_PROMPT.format(context=context, question=query)
    return llm.generate(query, system_prompt=system_prompt)


def generate_code(description: str, language: str = "python", model_path=None) -> str:
    """Генерирует код на указанном языке с учетом контекста RAG."""
    llm = LocalLLM(model_path=model_path)
    results = retrieve(description, top_k=TOP_K)
    context = build_context(results)

    if language.lower() == "sql":
        hint = (
            "Напиши SQL-запрос (или несколько). Укажи диалект СУБД (PostgreSQL/MySQL/SQLite). "
            "Включи DDL (CREATE TABLE), если нужно, и DML (INSERT/SELECT/UPDATE/DELETE). "
            "Добавь комментарии и пример использования."
        )
    else:
        hint = (
            "Напиши код на Python. Включи импорты, type hints, обработку исключений, "
            "документацию функций и пример вызова. Код должен быть готовым к запуску."
        )

    user_prompt = f"{hint}\n\nЗадание:\n{description}"
    return llm.generate(user_prompt, system_prompt=SYSTEM_PROMPT.format(context=context, question=user_prompt))
