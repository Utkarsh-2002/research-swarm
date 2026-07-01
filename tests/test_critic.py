from research_swarm.agents.critic import critique


def test_critique_parses_score_and_feedback(fake_llm):
    score, feedback = critique("q", "some report", fake_llm)

    assert score == 8.0
    assert feedback == "none"


def test_critique_defaults_when_unparseable():
    class Garbled:
        def invoke(self, prompt, *, max_new_tokens=512):
            return "not in the expected format at all"

    score, feedback = critique("q", "report", Garbled())

    assert score == 5.0
    assert feedback == "none"
