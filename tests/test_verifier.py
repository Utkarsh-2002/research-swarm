from research_swarm.agents import verifier


def _fake_pipeline_factory(entailment_score: float):
    def fake_pipeline(_inputs):
        return [
            {"label": "entailment", "score": entailment_score},
            {"label": "contradiction", "score": 1 - entailment_score},
        ]

    return fake_pipeline


def _make_finding(claim="Water boils at 100C at sea level."):
    return {
        "sub_question": "At what temperature does water boil?",
        "claim": claim,
        "source": {"url": "https://example.com", "title": "Example", "text": "Water boils at 100C."},
        "supported": False,
        "confidence": 0.0,
    }


def test_verify_marks_supported_above_threshold(monkeypatch):
    monkeypatch.setattr(verifier, "_get_nli_pipeline", lambda: _fake_pipeline_factory(0.9))
    verifier._get_nli_pipeline.cache_clear = lambda: None  # not an lru_cache instance anymore

    result = verifier.verify([_make_finding()])

    assert result[0]["supported"] is True
    assert result[0]["confidence"] == 0.9


def test_verify_marks_unsupported_below_threshold(monkeypatch):
    monkeypatch.setattr(verifier, "_get_nli_pipeline", lambda: _fake_pipeline_factory(0.1))

    result = verifier.verify([_make_finding(claim="The moon is made of cheese.")])

    assert result[0]["supported"] is False


def test_verify_handles_empty_findings():
    assert verifier.verify([]) == []
