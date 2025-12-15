from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

from openai import OpenAI


@dataclass
class LLMResponse:
    text: str


class OpenAIClient:
    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 3,
        timeout_s: float = 60.0,
    ) -> None:
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Please export OPENAI_API_KEY before running."
            )
        self._client = OpenAI(api_key=api_key, timeout=timeout_s)
        self._model = model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        self._max_retries = max(0, max_retries)

    def complete(self, prompt: str) -> LLMResponse:
        last_err: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                )
                text = (resp.choices[0].message.content or "").strip()
                return LLMResponse(text=text)
            except Exception as e:  # pragma: no cover
                last_err = e
                if attempt >= self._max_retries:
                    break
                time.sleep(2**attempt)
        raise RuntimeError(f"OpenAI request failed after retries: {last_err}")
