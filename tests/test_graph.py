import re

import pytest
from langgraph.types import Command

from paperscout import checks, config, graph as g, llm
from paperscout.report import bibtex, markdown
from paperscout.text import keywords

BODY = ("Reflection tokens let the model decide when retrieval is needed during generation. "
        "The approach reaches 54.9 accuracy on the PopQA benchmark in our experiments.")


def paper(n):
    return {"id": f"p{n}", "title": f"Reflection tokens study {n}", "authors": ["Zoë Müller"], "year": "2024",
            "venue": "arXiv", "abstract": "Reflection tokens steer retrieval.", "url": "https://x", "arxiv_id": str(n)}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Replace the network and the models. The stand-in reranker counts shared words."""
    fake = lambda pairs: [2 * len(set(keywords(q)) & set(keywords(d))) - 1 for q, d in pairs]
    monkeypatch.setattr("paperscout.ranking.rerank", fake)
    monkeypatch.setattr(checks, "rerank", fake)
    monkeypatch.setattr("paperscout.nodes.search.search_papers", lambda qs: ([paper(i) for i in range(4)], []))
    monkeypatch.setattr("paperscout.nodes.read.fetch_sections", lambda p: ([{"heading": "Method", "paragraphs": [BODY]}], True))
    monkeypatch.setattr(llm, "available", lambda: False)


CONFIG = {"configurable": {"thread_id": "t"}}


def run(question="How do reflection tokens work?"):
    return g.build_graph().invoke({"question": question, "autopilot": True}, CONFIG)


def test_quotes_without_a_language_model():
    state = run()
    quotes = [q for t in state["themes"] for q in t["quotes"]]
    assert quotes and all(q["text"] in state["evidence"][q["id"] - 1]["text"] for q in quotes)
    assert "## Passages cited" in markdown(state)


def test_pauses_twice_and_uses_the_answers():
    app = g.build_graph()
    first = app.invoke({"question": "How do reflection tokens work?"}, CONFIG)["__interrupt__"][0].value
    assert first["step"] == "plan"
    answer = Command(resume={"aspects": ["What are reflection tokens"], "queries": ["reflection"]})
    second = app.invoke(answer, CONFIG)["__interrupt__"][0].value
    assert second["step"] == "papers"
    final = app.invoke(Command(resume=["p2"]), CONFIG)
    assert [p["id"] for p in final["papers"]] == ["p2"] and final["queries"] == ["reflection"]


def test_widens_the_search_once(monkeypatch):
    calls = []
    monkeypatch.setattr("paperscout.nodes.search.search_papers", lambda qs: (calls.append(qs), ([], []))[1])
    state = run("reflection tokens retrieval")
    assert len(calls) == 2 and state["papers"] == []


def test_admits_what_it_cannot_answer():
    state = run("How do reflection tokens work, and what causes volcanic eruptions underwater?")
    assert len(state["unanswered"]) == 1 and "volcanic" in state["unanswered"][0]


def test_model_failure_falls_back_to_quotes(monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("quota")
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "ask", broken)
    state = run()
    assert state["themes"] and len(state["notes"]) == 2


def test_failed_sentences_are_revised(monkeypatch):
    good = "Reflection tokens decide when retrieval is needed [1]."
    replies = {llm.Plan: llm.Plan(aspects=["What are reflection tokens"], queries=["reflection tokens"]),
               llm.Review: llm.Review(review=f"{good} It reaches 71.3 accuracy on PopQA [1].", unanswered=[], notes=""),
               llm.Revision: llm.Revision(review=f"{good} It reaches 54.9 accuracy on PopQA [1].")}
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "ask", lambda model, prompt, schema, name, **values: replies[schema])
    state = run()
    assert "54.9" in state["review"] and all(c["ok"] for c in state["claims"])


def test_claim_check():
    review = ("## Results [9]\nReflection tokens decide when retrieval is needed.[1] It reaches 71.3 accuracy on PopQA [1]. "
              "Bananas are yellow fruit [1]. Reflection tokens work [7]. Nobody cites this sentence.")
    claims = checks.check_claims(review, [{"text": BODY, "paper": paper(1)}])
    assert [c["ok"] for c in claims] == [True, False, False, False, False]
    assert "71.3" in claims[1]["reason"] and "no citation" in claims[4]["reason"]


def test_bibtex_keys_are_unique():
    out = bibtex([paper(1), paper(1)])
    assert "@misc{muller2024reflection," in out and "@misc{muller2024reflectiona," in out


def test_readme_shows_the_real_graph():
    readme = (config.ROOT / "README.md").read_text("utf-8").split("```mermaid")[1].split("```")[0]
    drawn = set(re.findall(r"^\s*(\w+)(?:\(\[\w+\]\))? -.*> (\w+)", readme, re.M))
    names = {"__start__": "START", "__end__": "END"}
    real = {(names.get(e.source, e.source), names.get(e.target, e.target)) for e in g.build_graph().get_graph().edges}
    assert drawn == real
