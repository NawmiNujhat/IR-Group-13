from typing import Optional

from src.LLM.LLM import LLM


class QwenChatCompletion(LLM):
    """
    Placeholder class for Qwen 7B chat completion.

    Teammate note:
    - Implement API client setup in __init__
    - Implement OpenAI-compatible/message-based generation in generate
    - Return plain text string content
    """

    def __init__(self, model_name: str = "qwen-7b"):
        super().__init__(model_name)

    def generate(
        self,
        message: list[dict],
        max_tokens: int = 4000,
        temperature: float = 0.0,
        response_format: Optional[dict] = None,
    ) -> str | None:
        raise NotImplementedError(
            "Qwen 7B is selectable but not implemented yet. "
            "Please implement src/LLM/QwenChatCompletion.py."
        )