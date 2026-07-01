"""Fetch and clean a web page's main text so the verifier has real evidence
to check claims against, instead of trusting an unread search snippet."""
from __future__ import annotations

_HEADERS = {"User-Agent": "Mozilla/5.0 (research-swarm bot; +https://github.com)"}


def fetch_page_text(url: str, timeout: int = 10, max_chars: int = 4000) -> str:
    import requests
    from bs4 import BeautifulSoup

    try:
        resp = requests.get(url, headers=_HEADERS, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException:
        return ""

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    text = " ".join(soup.get_text(separator=" ").split())
    return text[:max_chars]
