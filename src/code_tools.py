# -*- coding: utf-8 -*-
"""Вспомогательные инструменты для работы с кодом (запуск Python, проверка SQL)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple


def run_python(code: str, timeout: int = 30) -> Tuple[str, str, int]:
    """Запускает Python-код в отдельном процессе. Возвращает (stdout, stderr, returncode)."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        tmp_path = f.name
    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired:
        return "", "Таймаут выполнения (> {} сек)".format(timeout), -1
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def extract_code_blocks(text: str, language: str = "python") -> List[str]:
    """Извлекает блоки кода из ответа модели."""
    import re

    pattern = rf"```{language}\n(.*?)\n```"
    return re.findall(pattern, text, flags=re.DOTALL | re.IGNORECASE)


def extract_first_code_block(text: str, language: str = "python") -> str:
    blocks = extract_code_blocks(text, language)
    return blocks[0] if blocks else ""
