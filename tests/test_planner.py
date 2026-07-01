from research_swarm.agents.planner import plan


def test_plan_parses_numbered_list(fake_llm):
    sub_questions = plan("What is quantum computing?", fake_llm, n=3)

    assert sub_questions == ["What is X?", "What is Y?", "What is Z?"]


def test_plan_includes_feedback_in_prompt(fake_llm):
    plan("What is quantum computing?", fake_llm, n=3, feedback="Cover more history.")

    assert any("Cover more history." in call for call in fake_llm.calls)


def test_plan_ignores_none_feedback(fake_llm):
    plan("What is quantum computing?", fake_llm, n=3, feedback="none")

    assert not any("critiqued as follows" in call for call in fake_llm.calls)
