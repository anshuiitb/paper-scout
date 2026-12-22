import httpx

from paperscout import sources as s


def paper(id, title="A b", **extra):
    return {"id": id, "title": title, "abstract": "z", **extra}


def test_dedupe_prefers_readable_copies():
    assert [p["id"] for p in s.dedupe([paper("x", "A b."), paper("arxiv:1", "a B", arxiv_id="1")])] == ["arxiv:1"]


def test_abstract_index():
    assert s.abstract_from_index({"world": [1], "Hello": [0]}) == "Hello world"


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
