import time

import httpx
import pytest

from paperscout import sources as s


@pytest.fixture(autouse=True)
def empty_cache():
    s._cache.clear()


def paper(id, title="A b", **extra):
    return {"id": id, "title": title, "abstract": "z", "url": "https://x", **extra}


def test_dedupe_prefers_readable_copies():
    assert [p["id"] for p in s.dedupe([paper("x", "A b."), paper("arxiv:1", "a B", arxiv_id="1")])] == ["arxiv:1"]


def test_plain_tex():
    assert s.plain_tex(r"\sim 13\%") == "~ 13%"
    assert s.plain_tex(r"\mathbf{x}\leq\alpha_{1}") == "x≤α_1"


def test_parse_arxiv_html():
    long = "This paragraph is long enough to be kept by the parser, with accuracy "
    html = f"""<div class="ltx_abstract"><p class="ltx_p">{long} in the abstract.</p></div>
      <section class="ltx_section"><h2>1 Method</h2><p class="ltx_p">{long}<math alttext="\\geq 5"></math>.</p></section>
      <section class="ltx_section"><h2>Acknowledgements</h2><p class="ltx_p">{long} thanks.</p></section>"""
    out = s.parse_arxiv(html)
    assert [x["heading"] for x in out] == ["Abstract", "1 Method"]
    assert out[1]["paragraphs"][0].endswith("≥ 5.")


def test_parse_jats():
    xml = f"<article><body><sec><title>Results</title><p>{'word ' * 12}</p></sec></body></article>"
    assert s.parse_jats(xml)[0]["heading"] == "Results"


def test_one_failing_source_does_not_fail_the_search(monkeypatch):
    def down(_query):
        raise httpx.ConnectError("down")
    monkeypatch.setattr(s, "SOURCES", {"Up": lambda q: [paper(q)], "Down": down})
    papers, failed = s.search_papers(["one"])
    assert [p["id"] for p in papers] == ["one"] and failed == ["Down"]


def test_falls_back_to_the_abstract(monkeypatch):
    def missing(*_a, **_k):
        raise httpx.HTTPError("404")
    monkeypatch.setattr(s, "_get", missing)
    assert s.fetch_sections(paper("arxiv:1", arxiv_id="1")) == ([{"heading": "Abstract", "paragraphs": ["z"]}], False)


def test_slow_sources_are_skipped_and_answers_are_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(s, "SEARCH_SECONDS", 0.2)
    monkeypatch.setattr(s, "SOURCES", {"Fast": lambda q: calls.append(q) or [paper(q)], "Slow": lambda q: time.sleep(0.6)})
    assert s.search_papers(["one"])[1] == ["Slow"]
    s.search_papers(["one"])
    assert calls == ["one"]


def test_arxiv_itself_is_the_backup(monkeypatch):
    feed = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2310.11511v1</id>
      <published>2023-10-17T00:00:00Z</published><title>Self-RAG</title><summary>Reflection.</summary>
      <author><name>Akari Asai</name></author></entry></feed>"""

    def get(url, **_params):
        if "huggingface" in url:
            raise httpx.HTTPError("429")
        return httpx.Response(200, text=feed)
    monkeypatch.setattr(s, "_get", get)
    found = s.search_arxiv("self-rag")[0]
    assert (found["arxiv_id"], found["authors"], found["year"]) == ("2310.11511", ["Akari Asai"], "2023")


def test_one_slow_search_does_not_hold_up_the_rest(monkeypatch):
    monkeypatch.setattr(s, "SOURCES", {"A": lambda q: time.sleep(3 if q == "q4" else 0) or [paper(q)]})
    start = time.time()
    found, failed = s.search_papers([f"q{i}" for i in range(5)])
    assert len(found) == 1 and failed == [] and time.time() - start < 2.5
