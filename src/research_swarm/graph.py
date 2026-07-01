"""Wires the planner / researcher / verifier / synthesizer / critic agents
into a LangGraph state machine with a genuine refine loop: if the critic
isn't satisfied and there's budget left, control returns to the planner
with concrete feedback instead of the graph just running once end-to-end
and returning whatever came out first."""
from __future__ import annotations

from langgraph.graph import END, StateGraph

from research_swarm.agents import critic as critic_agent
from research_swarm.agents import planner as planner_agent
from research_swarm.agents import researcher as researcher_agent
from research_swarm.agents import synthesizer as synthesizer_agent
from research_swarm.agents import verifier as verifier_agent
from research_swarm.llm.backend import LLM
from research_swarm.state import ResearchState

CRITIQUE_PASS_THRESHOLD = 7.0


def build_graph(llm: LLM, num_sub_questions: int = 3, max_iterations: int = 2):
    """Compiles the research-swarm graph. `llm` is injected so tests (and
    alternative backends) never have to touch a real model."""

    def plan_node(state: ResearchState) -> ResearchState:
        sub_questions = planner_agent.plan(
            state["query"], llm, n=num_sub_questions, feedback=state.get("critique_feedback")
        )
        return {**state, "sub_questions": sub_questions}

    def research_node(state: ResearchState) -> ResearchState:
        findings = []
        for sq in state["sub_questions"]:
            findings.extend(researcher_agent.research(sq, llm))
        return {**state, "findings": findings}

    def verify_node(state: ResearchState) -> ResearchState:
        verified = verifier_agent.verify(state["findings"])
        return {**state, "verified_findings": verified}

    def synthesize_node(state: ResearchState) -> ResearchState:
        report = synthesizer_agent.synthesize(state["query"], state["verified_findings"], llm)
        return {**state, "report": report}

    def critique_node(state: ResearchState) -> ResearchState:
        score, feedback = critic_agent.critique(state["query"], state["report"], llm)
        return {
            **state,
            "critique_score": score,
            "critique_feedback": feedback,
            "iteration": state.get("iteration", 0) + 1,
        }

    def route_after_critique(state: ResearchState) -> str:
        if state["critique_score"] >= CRITIQUE_PASS_THRESHOLD:
            return "done"
        if state["iteration"] >= state.get("max_iterations", max_iterations):
            return "done"
        return "revise"

    graph = StateGraph(ResearchState)
    graph.add_node("plan", plan_node)
    graph.add_node("research", research_node)
    graph.add_node("verify", verify_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("critique", critique_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "research")
    graph.add_edge("research", "verify")
    graph.add_edge("verify", "synthesize")
    graph.add_edge("synthesize", "critique")
    graph.add_conditional_edges("critique", route_after_critique, {"revise": "plan", "done": END})

    return graph.compile()
