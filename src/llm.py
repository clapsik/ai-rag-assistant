# -*- coding: utf-8 -*-
"""Интерфейс к локальной LLM (до 2 млрд параметров).
Основной бэкенд: llama-cpp-python (GGUF, работает на CPU, офлайн).
Резервный бэкенд: transformers + torch.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Optional

from config import DEFAULT_MODEL_PATH, N_CTX, N_THREADS, TEMPERATURE, TOP_P, MAX_TOKENS, REPEAT_PENALTY


class LocalLLM:
    """Обёртка над локальной моделью для генерации текста/кода."""

    def __init__(self, model_path: str | Path | None = None):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.backend: Optional[str] = None
        self._llm = None          # llama-cpp-python
        self._hf_model = None     # transformers
        self._hf_tokenizer = None
        self._load()

    # ------------------------------------------------------------------ #
    # Загрузка модели
    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Модель не найдена: {self.model_path}\n"
                f"Скачайте GGUF-файл модели (до 2 млрд параметров) и положите в папку models/.\n"
                f"Примеры: Qwen2.5-0.5B-Instruct.Q4_K_M.gguf, TinyLlama-1.1B-Chat.Q4_K_M.gguf"
            )

        # Пробуем llama-cpp-python (быстрее на CPU, меньше памяти)
        try:
            from llama_cpp import Llama  # type: ignore

            self._llm = Llama(
                model_path=str(self.model_path),
                n_ctx=N_CTX,
                n_threads=N_THREADS,
                verbose=False,
            )
            self.backend = "llama-cpp-python"
            return
        except ImportError:
            pass
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] llama-cpp-python не загрузился: {exc}")

        # Резерв: transformers
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
            import torch  # type: ignore

            self._hf_tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), local_files_only=True)
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                str(self.model_path),
                local_files_only=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                low_cpu_mem_usage=True,
            )
            if torch.cuda.is_available():
                self._hf_model = self._hf_model.to("cuda")
            self.backend = "transformers"
            return
        except ImportError:
            pass
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] transformers не загрузился: {exc}")

        raise RuntimeError(
            "Не удалось загрузить ни llama-cpp-python, ни transformers. "
            "Установите зависимости: pip install -r requirements.txt"
        )

    # ------------------------------------------------------------------ #
    # Генерация
    # ------------------------------------------------------------------ #
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Генерирует ответ на промпт."""
        if system_prompt is None:
            system_prompt = ""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        if self.backend == "llama-cpp-python":
            return self._generate_llama(messages)
        if self.backend == "transformers":
            return self._generate_hf(messages)
        raise RuntimeError("Бэкенд LLM не инициализирован")

    def _generate_llama(self, messages: List[Dict[str, str]]) -> str:
        from llama_cpp import Llama  # type: ignore

        # Формируем строку промпта в формате чата (зависит от модели, здесь общий шаблон)
        prompt_text = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                prompt_text += f"system\n{content}\n"
            elif role == "user":
                prompt_text += f"user\n{content}\n"
            elif role == "assistant":
                prompt_text += f"assistant\n{content}\n"
        prompt_text += "assistant\n"

        response = self._llm(
            prompt_text,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_TOKENS,
            repeat_penalty=REPEAT_PENALTY,
            stop=["user\n", "system\n"],
        )
        return response["choices"][0]["text"].strip()

    def _generate_hf(self, messages: List[Dict[str, str]]) -> str:
        import torch  # type: ignore

        # Собираем текст для transformers
        text = self._hf_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._hf_tokenizer(text, return_tensors="pt").to(self._hf_model.device)

        with torch.no_grad():
            outputs = self._hf_model.generate(
                **inputs,
                max_new_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPEAT_PENALTY,
                do_sample=True,
                pad_token_id=self._hf_tokenizer.eos_token_id,
            )

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self._hf_tokenizer.decode(generated, skip_special_tokens=True).strip()
