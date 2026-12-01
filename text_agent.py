"""Консольный текстовый агент: Anthropic Claude или OpenAI через ProxyAPI."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Literal

import anthropic
from dotenv import load_dotenv
from openai import APIConnectionError, APIError, APITimeoutError, OpenAI

load_dotenv()

ModeType = Literal["reasoning", "standard"]
ANTHROPIC_BASE_URL = "https://api.proxyapi.ru/anthropic"
OPENAI_BASE_URL = "https://openai.api.proxyapi.ru/v1"
ANTHROPIC_MODEL = "claude-haiku-4-5"  # актуальный Sonnet в ProxyAPI (или "claude-haiku-4-5" для линейки 4.5)
OPENAI_MODEL = "openai/gpt-4o-mini"


def _positive_int_env(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
        return value if value > 0 else default
    except ValueError:
        return default


class TextAgent:
    """Диалоговый агент с общей историей и двумя API-провайдерами."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        mode: ModeType = "reasoning",
        history_file: str | None = None,
        load_persisted_history: bool = False,
    ) -> None:
        self.anthropic_model = os.getenv("ANTHROPIC_MODEL", ANTHROPIC_MODEL)
        self.openai_model = os.getenv("OPENAI_MODEL", OPENAI_MODEL)
        self.anthropic_base_url = os.getenv("ANTHROPIC_BASE_URL", ANTHROPIC_BASE_URL)
        self.openai_base_url = os.getenv("PROXYAPI_BASE_URL", OPENAI_BASE_URL)
        self.thinking_budget = max(1024, _positive_int_env("THINKING_BUDGET_TOKENS", 1024))
        self.max_tokens = max(
            self.thinking_budget + 1,
            _positive_int_env("MAX_TOKENS", 2500),
        )
        self.timeout = float(os.getenv("REQUEST_TIMEOUT", "60"))
        self.history_file = Path(history_file or os.getenv("HISTORY_FILE", "chat_history.json"))

        self.anthropic_api_key = (
            api_key or os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")
        )
        self.openai_api_key = (
            api_key or os.getenv("OPENAI_API_KEY") or os.getenv("PROXYAPI_API_KEY")
        )
        self.anthropic_client = (
            anthropic.Anthropic(
                api_key=self.anthropic_api_key,
                base_url=self.anthropic_base_url,
                timeout=self.timeout,
            )
            if self.anthropic_api_key
            else None
        )
        self.client = (
            OpenAI(
                api_key=self.openai_api_key,
                base_url=self.openai_base_url,
                timeout=self.timeout,
            )
            if self.openai_api_key
            else None
        )

        self.system_prompt = ""
        self.conversation_history: List[Dict[str, Any]] = []
        self.last_thinking = ""
        self.last_reasoning_stats: Dict[str, Any] = {}
        self.last_elapsed_sec: float | None = None
        self.mode: ModeType = "reasoning"
        self.model = self.anthropic_model
        if model:
            if mode == "reasoning":
                self.anthropic_model = model
            else:
                self.openai_model = model
        self.set_mode(mode)

        if load_persisted_history:
            self.load_history()

    def set_mode(self, mode: ModeType) -> str:
        """Выбирает провайдера и модель, не сбрасывая историю переписки."""
        if mode == "reasoning":
            if self.anthropic_client is None:
                raise ValueError(
                    "Для Claude нужен ANTHROPIC_API_KEY или OPENAI_API_KEY в .env."
                )
            self.mode = "reasoning"
            self.model = self.anthropic_model
        elif mode == "standard":
            if self.client is None:
                raise ValueError("Для OpenAI нужен OPENAI_API_KEY в .env.")
            self.mode = "standard"
            self.model = self.openai_model
        else:
            raise ValueError(f"Неизвестный режим: {mode}")
        return self.model

    def add_message(self, role: str, content: str) -> None:
        """Добавляет реплику user или assistant в историю диалога."""
        if role not in ("user", "assistant"):
            raise ValueError("История диалога поддерживает роли user и assistant.")
        self.conversation_history.append({"role": role, "content": content})

    def _generate_anthropic_response(self) -> str:
        assert self.anthropic_client is not None
        formatted_messages = [
            {
                "role": msg["role"],
                "content": [{"type": "text", "text": str(msg["content"])}],
            }
            for msg in self.conversation_history
        ]

        params: Dict[str, Any] = {
            "model": self.anthropic_model,
            "max_tokens": self.max_tokens,
            "thinking": {
                "type": "enabled",
                "budget_tokens": self.thinking_budget,
            },
            "messages": formatted_messages,
        }
        if self.system_prompt:
            params["system"] = self.system_prompt

        response = self.anthropic_client.messages.create(**params)
        thinking_parts: List[str] = []
        text_parts: List[str] = []
        for block in response.content:
            block_type = getattr(block, "type", None)
            if block_type == "thinking":
                value = getattr(block, "thinking", "")
                if value:
                    thinking_parts.append(value)
            elif block_type == "text":
                value = getattr(block, "text", "")
                if value:
                    text_parts.append(value)

        self.last_thinking = "\n".join(thinking_parts).strip()
        usage = getattr(response, "usage", None)
        self.last_reasoning_stats = {
            "model": getattr(response, "model", self.anthropic_model),
            "thinking_enabled": True,
            "budget_tokens": self.thinking_budget,
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "stop_reason": getattr(response, "stop_reason", None),
        }
        return "".join(text_parts).strip()

    def _generate_openai_response(self) -> str:
        assert self.client is not None
        messages: List[Dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(message.copy() for message in self.conversation_history)

        response = self.client.chat.completions.create(
            model=self.openai_model,
            messages=messages,
            timeout=self.timeout,
        )
        self.last_thinking = ""
        usage = getattr(response, "usage", None)
        self.last_reasoning_stats = {
            "model": getattr(response, "model", self.openai_model),
            "thinking_enabled": False,
            "input_tokens": getattr(usage, "prompt_tokens", None),
            "output_tokens": getattr(usage, "completion_tokens", None),
        }
        return response.choices[0].message.content or ""

    def generate_response(self, user_message: str) -> str:
        """Отправляет реплику, сохраняя отдельно размышления и показатели reasoning."""
        self.add_message("user", user_message)
        started_at = time.perf_counter()
        try:
            if self.mode == "reasoning":
                answer = self._generate_anthropic_response()
            else:
                answer = self._generate_openai_response()
        except Exception:
            self.conversation_history.pop()
            raise

        self.last_elapsed_sec = round(time.perf_counter() - started_at, 2)
        self.last_reasoning_stats["elapsed_sec"] = self.last_elapsed_sec
        self.add_message("assistant", answer)
        return answer

    def clear_history(self) -> None:
        """Очищает историю переписки, сохраняя системную инструкцию."""
        self.conversation_history.clear()
        self.last_thinking = ""
        self.last_reasoning_stats = {}

    def get_history(self) -> List[Dict[str, Any]]:
        """Возвращает копию истории диалога."""
        return [message.copy() for message in self.conversation_history]

    def set_system_prompt(self, prompt: str) -> None:
        """Хранит системную инструкцию отдельно от Anthropic messages history."""
        self.system_prompt = prompt

    def save_history(self) -> None:
        """Сохраняет историю и системный промпт в JSON-файл."""
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        temp_file = self.history_file.with_suffix(f"{self.history_file.suffix}.tmp")
        payload = {
            "mode": self.mode,
            "model": self.model,
            "system_prompt": self.system_prompt,
            "messages": self.conversation_history,
        }
        temp_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp_file, self.history_file)

    def load_history(self) -> int:
        """Загружает историю; старый system message переносит в system_prompt."""
        if not self.history_file.exists():
            return 0
        try:
            data = json.loads(self.history_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Не удалось прочитать историю '{self.history_file}': {exc}")
            return 0

        if not isinstance(data, dict):
            return 0
        self.system_prompt = str(data.get("system_prompt", self.system_prompt))
        raw_messages = data.get("messages", [])
        if not isinstance(raw_messages, list):
            return 0

        loaded: List[Dict[str, Any]] = []
        for item in raw_messages:
            if not isinstance(item, dict) or "role" not in item or "content" not in item:
                continue
            role = str(item["role"])
            content = item["content"]
            if role in ("system", "developer"):
                self.system_prompt = str(content)
            elif role in ("user", "assistant") and isinstance(content, str):
                loaded.append({"role": role, "content": content})
        self.conversation_history = loaded
        return len(loaded)

    def list_available_models(self) -> List[str]:
        """Возвращает модели, доступные через OpenAI-совместимый ProxyAPI endpoint."""
        if self.client is None:
            raise ValueError("Для получения списка моделей нужен OPENAI_API_KEY.")
        models = self.client.models.list(timeout=self.timeout)
        return sorted(model.id for model in models.data)


def _print_help() -> None:
    print(
        "Команды: /mode 1|2 — сменить модель, /history — размер истории, "
        "/models — список моделей OpenAI API, /reset — очистить историю, "
        "/help — справка, /exit — сохранить историю и выйти."
    )


def _format_request_error(exc: Exception) -> str:
    if isinstance(exc, APITimeoutError) or isinstance(exc, anthropic.APITimeoutError):
        return "Истекло время ожидания ответа от API."
    if isinstance(exc, APIConnectionError) or isinstance(exc, anthropic.APIConnectionError):
        return "Не удалось подключиться к ProxyAPI. Проверьте соединение и base_url."
    if isinstance(exc, APIError):
        return f"Ошибка OpenAI API (HTTP {getattr(exc, 'status_code', 'unknown')}): {exc}"
    if isinstance(exc, anthropic.APIStatusError):
        return f"Ошибка Anthropic API (HTTP {exc.status_code}): {exc}"
    return f"Ошибка запроса: {exc}"


def _choose_startup_mode() -> ModeType:
    while True:
        choice = input(
            "Выберите модель: [1/Enter] Claude Sonnet с thinking, "
            "[2] OpenAI gpt-4o-mini: "
        ).strip()
        if choice in ("", "1"):
            return "reasoning"
        if choice == "2":
            return "standard"
        print("Введите 1, 2 или нажмите Enter.")


def main() -> None:
    """Спрашивает режим и запускает консольный диалог."""
    mode = _choose_startup_mode()
    try:
        agent = TextAgent(mode=mode, load_persisted_history=True)
    except ValueError as exc:
        print(f"Ошибка настройки: {exc}")
        return

    print(f"Режим: {agent.mode} | Модель: {agent.model}")
    print(f"Загружено сообщений: {len(agent.conversation_history)}")
    _print_help()

    while True:
        try:
            user_message = input(f"\n[{agent.mode}] Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            agent.save_history()
            print("\nИстория сохранена. Чат завершён.")
            break

        command = user_message.lower()
        if command in ("/exit", "/quit", "exit", "quit"):
            agent.save_history()
            print("История сохранена. Чат завершён.")
            break
        if command == "/help":
            _print_help()
            continue
        if command == "/history":
            print(f"Сообщений в истории: {len(agent.conversation_history)}")
            continue
        if command == "/reset":
            agent.clear_history()
            agent.save_history()
            print("История очищена.")
            continue
        if command == "/models":
            try:
                print("Доступные модели:", ", ".join(agent.list_available_models()))
            except Exception as exc:
                print(_format_request_error(exc))
            continue
        if command.startswith("/mode"):
            parts = user_message.split(maxsplit=1)
            selection = parts[1].strip().lower() if len(parts) > 1 else ""
            try:
                if selection in ("1", "reasoning", "thinking", "claude"):
                    model = agent.set_mode("reasoning")
                elif selection in ("2", "standard", "openai"):
                    model = agent.set_mode("standard")
                else:
                    print("Использование: /mode 1 или /mode 2")
                    continue
                print(f"Режим переключён: {agent.mode} | {model}")
            except ValueError as exc:
                print(exc)
            continue
        if not user_message:
            continue

        try:
            answer = agent.generate_response(user_message)
            agent.save_history()
        except Exception as exc:
            print(_format_request_error(exc))
            continue

        print("\n--- Показатели reasoning ---")
        print(agent.last_reasoning_stats)
        if agent.last_thinking:
            print("\n[Размышления модели]:\n" + agent.last_thinking)
        print("\n[Ответ бота]:\n" + answer)


if __name__ == "__main__":
    main()