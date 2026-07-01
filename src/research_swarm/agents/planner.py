"""Planner agent: breaks a broad research question into focused
sub-questions the researcher agents can attack independently. When the
critic sends feedback back on a revision loop, the planner re-plans with
that feedback in mind instead of repeating the same sub-questions."""
from __future__ import annotations

import re
from typing import List, Optional

from research_swarm.llm.backend import LLM

_PROMPT = """You are a research planner. Break the user's question into \
{n} focused, non-overlapping sub-questions that together cover the topic. \
Reply with ONLY a numbered list, one sub-question per line.

Question: {query}
{feedback_block}
Sub-questions:"""


def plan(query: str, llm: LLM, n: int = 3, feedback: Optional[str] = None) -> List[str]:
    feedback_block = ""
    if feedback and feedback.lower() != "none":
        feedback_block = (
            f"\nThe previous attempt was critiqued as follows -- address this gap "
            f"in the new plan:\n{feedback}\n"
        )

    raw = llm.invoke(_PROMPT.format(n=n, query=query, feedback_block=feedback_block))
    return _parse_numbered_list(raw, n)


def _parse_numbered_list(raw: str, n: int) -> List[str]:
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    cleaned = []
    for line in lines:
        line = re.sub(r"^\s*\d+[\.\)]\s*", "", line)
        line = re.sub(r"^\s*[-*]\s*", "", line)
        if line:
            cleaned.append(line)
    return cleaned[:n] if cleaned else [raw.strip()]
