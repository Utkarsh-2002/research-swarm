"""End-to-end test of the compiled LangGraph graph. Web search, page
fetching and the NLI verifier are all monkeypatched so the whole pipeline
runs offline and deterministically."""
from __future__ import annotations

from research_swarm.agents import researcher as researcher_agent
from research_swarm.agents import verifier as verifier_agent
from research_swarm.graph import build_graph


def _fake_research(sub_question, llm, max_sources=2):
    return [
        {
            "sub_question": sub_question,
            "claim": f"A grounded claim answering: {sub_question}",
            "source": {"url": "https://example.com", "title": "Example", "text": "supporting text"},
            "supported": False,
            "confidence": 0.0,
        }
    ]


def _fake_verify(findings):
    return [{**f, "supported": True, "confidence": 0.95} for f in findings]


def test_graph_runs_end_to_end_and_terminates(monkeypatch, fake_llm):
    monkeypatch.setattr(researcher_agent, "research", _fake_research)
    monkeypatch.setattr(verifier_agent, "verify", _fake_verify)

    app = build_graph(fake_llm, num_sub_questions=3, max_iterations=2)
    final_state = app.invoke({"query": "What is quantum computing?", "iteration": 0, "max_iterations": 2})

    assert final_state["critique_score"] == 8.0  # >= threshold, should stop after one pass
    assert final_state["iteration"] == 1
    assert "Report" in final_state["report"]
    assert len(final_state["verified_findings"]) == 3


def test_graph_loops_until_max_iterations_when_critic_unsatisfied(monkeypatch):
    monkeypatch.setattr(researcher_agent, "research", _fake_research)
    monkeypatch.setattr(verifier_agent, "verify", _fake_verify)

    class LowScoreLLM:
        def invoke(self, prompt, *, max_new_tokens=512):
            if "research planner" in prompt:
                return "1. Sub Q"
            if "Rate this research report" in prompt:
                return "SCORE: 3\nFEEDBACK: needs more depth"
            if "well-structured markdown research report" in prompt:
                return "# Draft report"
            return "grounded answer"

    app = build_graph(LowScoreLLM(), num_sub_questions=1, max_iterations=2)
    final_state = app.invoke({"query": "q", "iteration": 0, "max_iterations": 2})

    # Critic never passes, so the graph should stop once max_iterations is hit,
    # not loop forever.
    assert final_state["iteration"] == 2
    assert final_state["critique_score"] == 3.0
