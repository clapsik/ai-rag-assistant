#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CLI RAG-ассистент для программирования на Python и SQL (офлайн, до 2 млрд параметров)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Добавляем src в путь, чтобы импортировать модули проекта
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import ensure_dirs, DEFAULT_MODEL_PATH  # noqa: E402
from rag import ask, generate_code, ingest_path, store  # noqa: E402
from code_tools import run_python, extract_first_code_block  # noqa: E402


def cmd_ingest(args: argparse.Namespace) -> None:
    ensure_dirs()
    path = Path(args.path)
    count = ingest_path(path)
    print(f"[ok] проиндексировано фрагментов: {count}. Всего в базе: {store.size}")


def cmd_ask(args: argparse.Namespace) -> None:
    ensure_dirs()
    answer = ask(args.question, model_path=args.model, top_k=args.top_k)
    print("\n=== Ответ ===\n")
    print(answer)


def cmd_code(args: argparse.Namespace) -> None:
    ensure_dirs()
    lang = args.language
    answer = generate_code(args.description, language=lang, model_path=args.model)
    print(f"\n=== Код ({lang}) ===\n")
    print(answer)

    if args.run and lang == "python":
        code = extract_first_code_block(answer, "python")
        if code:
            print("\n=== Запуск сгенерированного кода ===\n")
            out, err, rc = run_python(code)
            if out:
                print("stdout:\n", out)
            if err:
                print("stderr:\n", err)
            print(f"returncode: {rc}")
        else:
            print("[info] не найден блок кода python для запуска")


def cmd_clear(args: argparse.Namespace) -> None:
    ensure_dirs()
    store.clear()
    print("[ok] векторная база очищена")


def cmd_info(args: argparse.Namespace) -> None:
    ensure_dirs()
    print("=== Информация о системе ===")
    print(f"Директория данных:  {Path(args.data) if args.data else 'data/'}")
    print(f"Путь к модели:      {DEFAULT_MODEL_PATH}")
    print(f"Модель существует:  {DEFAULT_MODEL_PATH.exists()}")
    print(f"Фрагментов в базе:  {store.size}")
    print(f"Размер чанка:       {__import__('config', fromlist=['CHUNK_SIZE']).CHUNK_SIZE} символов")
    print(f"Топ-K извлечения:   {__import__('config', fromlist=['TOP_K']).TOP_K}")


def cmd_interactive(args: argparse.Namespace) -> None:
    ensure_dirs()
    from rag import ask  # локальный импорт, чтобы не тянуть лишнее

    print("=== Интерактивный режим RAG-ассистента ===")
    print("Команды: /exit — выход, /clear — очистить базу, /ingest <путь> — добавить документы")
    print("Введите вопрос или описание кода.\n")

    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"/exit", "/quit", "выход"}:
            print("До свидания!")
            break
        if user_input.lower() == "/clear":
            store.clear()
            print("[ok] база очищена")
            continue
        if user_input.lower().startswith("/ingest "):
            p = user_input[len("/ingest "):].strip()
            try:
                count = ingest_path(Path(p))
                print(f"[ok] проиндексировано фрагментов: {count}, всего: {store.size}")
            except Exception as exc:  # noqa: BLE001
                print(f"[ошибка] {exc}")
            continue
        if user_input.lower().startswith("/code "):
            desc = user_input[len("/code "):].strip()
            answer = generate_code(desc, language="python", model_path=args.model)
            print(answer)
            continue
        if user_input.lower().startswith("/sql "):
            desc = user_input[len("/sql "):].strip()
            answer = generate_code(desc, language="sql", model_path=args.model)
            print(answer)
            continue

        answer = ask(user_input, model_path=args.model, top_k=args.top_k)
        print(answer)
        print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Офлайн RAG-ассистент для Python и SQL (до 2 млрд параметров)"
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Путь к GGUF-файлу модели (до 2 млрд параметров).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Количество фрагментов для извлечения (по умолчанию 5).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Проиндексировать файлы/папку в RAG-базу")
    p_ingest.add_argument("path", help="Путь к файлу или папке с документами")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Задать вопрос с использованием RAG")
    p_ask.add_argument("question", help="Вопрос")
    p_ask.set_defaults(func=cmd_ask)

    p_code = sub.add_parser("code", help="Сгенерировать код (python/sql)")
    p_code.add_argument("description", help="Описание того, что нужно сделать")
    p_code.add_argument(
        "-l", "--language", choices=["python", "sql"], default="python", help="Язык кода"
    )
    p_code.add_argument(
        "-r", "--run", action="store_true", help="Запустить сгенерированный Python-код"
    )
    p_code.set_defaults(func=cmd_code)

    p_clear = sub.add_parser("clear", help="Очистить векторную базу")
    p_clear.set_defaults(func=cmd_clear)

    p_info = sub.add_parser("info", help="Информация о системе")
    p_info.set_defaults(func=cmd_info)

    p_inter = sub.add_parser("interactive", help="Интерактивный режим")
    p_inter.set_defaults(func=cmd_interactive)

    return parser


def main() -> None:
    ensure_dirs()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
