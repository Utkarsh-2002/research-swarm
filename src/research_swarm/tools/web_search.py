"""Free, keyless web search used by the researcher agent (no API key
required -- keeps the whole project runnable at zero cost)."""
from __future__ import annotations

from typing import List, TypedDict


class SearchResult(TypedDict):
    title: str
    url: str
    snippet: str


def web_search(query: str, max_results: int = 5) -> List[SearchResult]:
    from ddgs import DDGS  # lazy import: only needed when actually searching

    results: List[SearchResult] = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append(
                {
                    "title": r.get("title", ""),
                    "url": r.get("href") or r.get("link", ""),
                    "snippet": r.get("body", ""),
                }
            )
    return results
