import pytest

from paperscout import config, llm


@pytest.fixture
def asked(monkeypatch):
    """Records which models are asked. The Groq ones are all over their limit."""
    calls = []

    def ask(model, *args, retries=3, **values):
        calls.append((model, retries))
        if not llm.is_gemini(model):
            raise RuntimeError("over its limit")
        return "answer"

    monkeypatch.setattr(llm, "ask", ask)
    monkeypatch.setattr(config, "GROQ_API_KEY", "groq")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "gemini")
    return calls


def test_gemini_answers_when_groq_is_over_its_limits(asked):
    assert llm.make_plan("q") == "answer"
    # The Groq models are not waited for, because Gemini is free.
    assert asked == [(config.PLAN_MODEL, 0), (config.CHECK_MODEL, 0), (config.GEMINI_MODEL, 3)]


def test_without_a_gemini_key_the_last_groq_model_waits(asked, monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    with pytest.raises(RuntimeError):
        llm.make_plan("q")
    assert asked == [(config.PLAN_MODEL, 0), (config.CHECK_MODEL, 3)]


def test_gemini_alone_is_enough(asked, monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    assert llm.available() and llm.make_plan("q") == "answer"
    assert asked == [(config.GEMINI_MODEL, 3)]
