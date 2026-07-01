"""Shared test fixtures. Everything here is offline: no network calls, no
model downloads. The FakeLLM inspects the prompt to decide which agent is
calling it and returns a canned but realistic response, so the full graph
can be exercised in CI without needing Hugging Face credentials."""
from __future__ import annotations

import pytest


class FakeLLM:
    """Drop-in replacement for the LLM protocol used across agents."""

    def __init__(self, final_score: float = 8.0):
        self.final_score = final_score
        self.calls: list[str] = []

    def invoke(self, prompt: str, *, max_new_tokens: int = 512) -> str:
        self.calls.append(prompt)

        if "research planner" in prompt:
            return "1. What is X?\n2. What is Y?\n3. What is Z?"

        if "Rate this research report" in prompt:
            return f"SCORE: {self.final_score}\nFEEDBACK: none"

        if "well-structured markdown research report" in prompt:
            return "# Report\n\nSome synthesized content. [1]\n\n## Sources\n[1] example.com"

        # researcher-style "answer using only this source" prompts
        return "The source confirms the claim clearly."


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()
