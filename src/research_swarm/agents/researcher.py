"""Researcher agent: for one sub-question, searches the web, fetches the
top sources' actual page text, and asks the LLM to extract a claim that is
grounded in that specific source (not just its own memory)."""
from __future__ import annotations

from typing import List

from research_swarm.llm.backend import LLM
from research_swarm.state import Finding, SourceSnippet
from research_swarm.tools.fetch_page import fetch_page_text
from research_swarm.tools.web_search import web_search

_PROMPT = """Using ONLY the source text below, answer the sub-question in \
1-2 sentences. If the source does not actually answer it, reply exactly \
with: NOT_FOUND

Sub-question: {sub_question}

Source ({url}):
{text}

Answer:"""


def research(sub_question: str, llm: LLM, max_sources: int = 2) -> List[Finding]:
    findings: List[Finding] = []
    results = web_search(sub_question, max_results=max_sources)

    for r in results:
        page_text = fetch_page_text(r["url"]) or r["snippet"]
        if not page_text:
            continue

        claim = llm.invoke(
            _PROMPT.format(sub_question=sub_question, url=r["url"], text=page_text[:3000])
        ).strip()

        if not claim or claim == "NOT_FOUND":
            continue

        source: SourceSnippet = {"url": r["url"], "title": r["title"], "text": page_text}
        findings.append(
            {
                "sub_question": sub_question,
                "claim": claim,
                "source": source,
                "supported": False,
                "confidence": 0.0,
            }
        )

    return findings
