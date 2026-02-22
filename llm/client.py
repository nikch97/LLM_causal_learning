from __future__ import annotations

import os
import time
import json
from dataclasses import dataclass
from typing import Optional

from openai import OpenAI
#for testing without API
def generate(prompt: str) -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    # ✅ MOCK MODE (no key)
    # new repo
    if not api_key:
        fake = {
            "glaucoma": "unknown",
            "type": None,
            "risk_factors": [],
            "severity": "unknown",
            "eye": "unknown",
            "treatment": "unknown",
            "medications": []
        }
        return (
            "Paragraph: Unable to call the LLM (no API key provided). "
            "This is a mock enrichment output for pipeline testing.\n\n"
            "JSON:\n```json\n" + json.dumps(fake, indent=2) + "\n```"
        )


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
        import re

        api_key = (os.getenv("OPENAI_API_KEY") or "").strip()

        # MOCK MODE
        if (not api_key) or ("..." in api_key) or (api_key.lower() in {"dummy", "test", "changeme"}):
            # extract note text from the prompt
            m = re.search(r"NOTE:(.*)", prompt, re.DOTALL | re.IGNORECASE)
            note_text = m.group(1).strip() if m else prompt.strip()

            fake = {
                "note_used": note_text,
                "glaucoma": "unknown",
                "risk_factors": [],
                "severity": "unknown",
                "treatment": "unknown"
            }

            text = (
                f"{note_text}\n\n"
                "```json\n"
                + json.dumps(fake, indent=2)
                + "\n```"
            )
            return LLMResponse(text=text)

        # real API call (unchanged)
        last_err = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                )
                return LLMResponse(text=(resp.choices[0].message.content or "").strip())
            except Exception as e:
                last_err = e
                if attempt >= self._max_retries:
                    break

        raise RuntimeError(f"OpenAI request failed after retries: {last_err}")

    
        
        
        
        
        
        

    # def complete(self, prompt: str) -> LLMResponse:
    #     last_err: Exception | None = None
    #     for attempt in range(self._max_retries + 1):
    #         try:
    #             resp = self._client.chat.completions.create(
    #                 model=self._model,
    #                 messages=[{"role": "user", "content": prompt}],
    #                 temperature=0,
    #             )
    #             text = (resp.choices[0].message.content or "").strip()
    #             return LLMResponse(text=text)
    #         except Exception as e:  # pragma: no cover
    #             last_err = e
    #             if attempt >= self._max_retries:
    #                 break
    #             time.sleep(2**attempt)
    #     raise RuntimeError(f"OpenAI request failed after retries: {last_err}")
