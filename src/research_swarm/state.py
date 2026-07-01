"""Shared state schema passed between every node in the LangGraph graph."""
from __future__ import annotations

from typing import List, TypedDict


class SourceSnippet(TypedDict):
    url: str
    title: str
    text: str


class Finding(TypedDict):
    sub_question: str
    claim: str
    source: SourceSnippet
    supported: bool
    confidence: float


class ResearchState(TypedDict, total=False):
    query: str
    sub_questions: List[str]
    findings: List[Finding]
    verified_findings: List[Finding]
    report: str
    critique_score: float
    critique_feedback: str
    iteration: int
    max_iterations: int
