"""Critic agent: scores the draft report and, if it falls short, hands
concrete feedback back to the planner so the graph can loop and refine
instead of always shipping a shallow first draft."""
from __future__ import annotations

import re
from typing import Tuple

from research_swarm.llm.backend import LLM

_PROMPT = """Rate this research report on a 0-10 scale for coverage, \
accuracy-to-sources, and clarity. Reply in exactly this format:

SCORE: <number>
FEEDBACK: <one sentence on the biggest gap, or "none">

Question: {query}

Report:
{report}"""


def critique(query: str, report: str, llm: LLM) -> Tuple[float, str]:
    raw = llm.invoke(_PROMPT.format(query=query, report=report))

    score_match = re.search(r"SCORE:\s*([\d.]+)", raw)
    feedback_match = re.search(r"FEEDBACK:\s*(.+)", raw)

    score = float(score_match.group(1)) if score_match else 5.0
    feedback = feedback_match.group(1).strip() if feedback_match else "none"
    return score, feedback
