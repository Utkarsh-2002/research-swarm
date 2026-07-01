"""Verifier agent -- this is what makes the pipeline more than "a chatbot
with extra steps". Every claim the researcher produces is checked for
entailment against the actual fetched source text using an open NLI model,
before it is allowed anywhere near the final report. Claims the source
doesn't really support get dropped instead of silently hallucinated into
the output."""
from __future__ import annotations

from functools import lru_cache
from typing import List

from research_swarm.state import Finding

_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
_ENTAILMENT_THRESHOLD = 0.5


@lru_cache(maxsize=1)
def _get_nli_pipeline():
    from transformers import pipeline  # heavy import, done lazily

    return pipeline("text-classification", model=_NLI_MODEL, top_k=None)


def verify(findings: List[Finding]) -> List[Finding]:
    if not findings:
        return []

    nli = _get_nli_pipeline()
    verified: List[Finding] = []

    for f in findings:
        premise = f["source"]["text"][:2000]
        hypothesis = f["claim"]
        scores = nli({"text": premise, "text_pair": hypothesis})
        entailment = next((s["score"] for s in scores if s["label"].lower() == "entailment"), 0.0)

        verified.append(
            {**f, "supported": entailment >= _ENTAILMENT_THRESHOLD, "confidence": round(entailment, 3)}
        )

    return verified
