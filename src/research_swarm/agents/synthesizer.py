"""Synthesizer agent: merges only the *verified* findings into a cited
markdown report. Unsupported claims never reach this stage, so the report
can't cite something the source didn't actually say."""
from __future__ import annotations

from typing import List

from research_swarm.llm.backend import LLM
from research_swarm.state import Finding

_PROMPT = """Write a well-structured markdown research report answering: \
{query}

Use ONLY the verified findings below. Cite each fact inline as [n], and \
list the numbered sources at the end under a "## Sources" heading.

Verified findings:
{findings_block}

Report:"""


def synthesize(query: str, findings: List[Finding], llm: LLM) -> str:
    supported = [f for f in findings if f["supported"]]
    if not supported:
        return f"# {query}\n\nNo verified findings were available to answer this question."

    findings_block = "\n".join(
        f"[{i + 1}] ({f['source']['url']}) {f['claim']}" for i, f in enumerate(supported)
    )
    return llm.invoke(_PROMPT.format(query=query, findings_block=findings_block), max_new_tokens=1024)
