"""
Pluggable LLM backend so this pipeline never has to depend on a paid API.

Two backends are supported out of the box:

- "local": runs a small open-weight instruct model directly on your machine
  via `transformers`. Zero cost, zero API key, works fully offline after the
  first model download (defaults to Qwen2.5-1.5B-Instruct).
- "hf_inference": calls the free-tier Hugging Face Inference API for larger
  hosted models when you'd rather not run anything locally.

Anthropic/OpenAI are intentionally not first-class here. The point of this
project is that anyone can clone it and run it for $0 -- swap LLM_BACKEND
and HF_MODEL in .env and you're running on entirely open models.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol


class LLM(Protocol):
    def invoke(self, prompt: str, *, max_new_tokens: int = 512) -> str: ...


@dataclass
class LocalTransformersLLM:
    """Runs entirely on your own machine (CPU or GPU), no network calls."""

    model_name: str

    def __post_init__(self) -> None:
        from transformers import pipeline  # heavy import, done lazily

        self._pipe = pipeline("text-generation", model=self.model_name, device_map="auto")

    def invoke(self, prompt: str, *, max_new_tokens: int = 512) -> str:
        messages = [{"role": "user", "content": prompt}]
        out = self._pipe(messages, max_new_tokens=max_new_tokens, do_sample=False)
        return out[0]["generated_text"][-1]["content"]


@dataclass
class HFInferenceLLM:
    """Calls the Hugging Face Inference API (free tier available)."""

    model_name: str
    token: str | None = None

    def __post_init__(self) -> None:
        from huggingface_hub import InferenceClient

        self._client = InferenceClient(model=self.model_name, token=self.token)

    def invoke(self, prompt: str, *, max_new_tokens: int = 512) -> str:
        resp = self._client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_new_tokens,
        )
        return resp.choices[0].message.content


@lru_cache(maxsize=1)
def get_llm() -> LLM:
    """Factory that reads LLM_BACKEND / HF_MODEL / LOCAL_MODEL from the
    environment and returns a ready-to-use backend."""
    backend = os.getenv("LLM_BACKEND", "hf_inference")

    if backend == "local":
        model = os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
        return LocalTransformersLLM(model_name=model)

    if backend == "hf_inference":
        model = os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")
        return HFInferenceLLM(model_name=model, token=os.getenv("HUGGINGFACEHUB_API_TOKEN"))

    raise ValueError(f"Unknown LLM_BACKEND: {backend!r} (expected 'local' or 'hf_inference')")
