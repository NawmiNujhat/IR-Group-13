import re
from typing import Optional

import ollama

from src.LLM.LLM import LLM


class QwenChatCompletion(LLM):
    """
    Qwen chat completion via Ollama local inference.
    Implements the same interface as GPTChatCompletion so it can be
    used as a drop-in replacement in queryProcessorRunner.py.
    """

    def __init__(self, model_name: str = "qwen3:8b"):
        super().__init__(model_name)

    def generate(
        self,
        message: list[dict],
        max_tokens: int = 4000,
        temperature: float = 0.0,
        response_format: Optional[dict] = None,
    ) -> str | None:

        kwargs = {
            "model": self.model_name,
            "messages": message,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "seed": 42,
                "num_ctx": 8192,
            },
        }

        if response_format is not None:
            kwargs["format"] = "json"
            schema = response_format.get("json_schema", {}).get("schema", {})
            answer_type = schema.get("properties", {}).get("answer", {}).get("type")
            if answer_type == "array":
                system_hint = (
                    ' Always respond with a JSON object where "answer" is a'
                    ' JSON array of strings, e.g. {"answer": ["item1", "item2"]}.'
                )
                messages = [m.copy() for m in message]
                for msg in messages:
                    if msg["role"] == "system":
                        msg["content"] += system_hint
                        break
                kwargs["messages"] = messages

        for attempt in range(3):
            try:
                response = ollama.chat(**kwargs)
            except Exception as e:
                print(f"Ollama error (attempt {attempt + 1}/3): {e}")
                continue

            content = response.message.content
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

            if content:
                return content

            print(f"Empty response from Qwen (attempt {attempt + 1}/3), retrying...")

        return None