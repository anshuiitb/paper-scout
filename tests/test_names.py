import pytest

from paperscout import config, names


def paper(title, abstract="Something else."):
    return {"id": title, "title": title, "abstract": abstract}


def test_names_come_from_the_question():
    assert names.names_in("How does Self-RAG's design compare to standard RAG and LoRA?") == ["Self-RAG", "LoRA"]
    assert names.names_in('What does "Attention Is All You Need" say?') == ["Attention Is All You Need"]
    assert names.names_in("What causes hallucination in LLMs?") == []


def test_the_model_can_add_titles_but_not_new_names():
    suggested = [("ResNet", "Deep Residual Learning"), ("Adam", "Adam: A Method"), ("BERT", "BERT: Pre-training"), ("depth", "")]
    named = names.with_titles("Does ResNet train well with Adam at any depth?", suggested)
    assert named == [{"name": "ResNet", "title": "Deep Residual Learning"}, {"name": "Adam", "title": "Adam: A Method"}]


def test_planned_searches_always_keep_some_room():
    named = [{"name": f"N{i}", "title": f"Title {i}"} for i in range(8)]
    searches = names.add_searches(named, ["a", "b", "c", "d"])
    assert len(searches) == config.MAX_SEARCHES and searches[-3:] == ["a", "b", "c"]
    assert names.add_searches([{"name": "LoRA", "title": ""}], ["a"]) == ["LoRA", "a"]


@pytest.mark.parametrize("abstract, own", [
    ("To this end, we propose the Corrective Retrieval Augmented Generation (CRAG) to improve robustness.", True),
    ("To address these, we propose CRAG, a novel approach.", True),
    ("We present a method called \\textbf{CRAG}.", True),
    ("We present CRAG-MM, a benchmark.", False),
    ("There is a model called Corrective Retrieval Augmented Generation (CRAG).", False),
    ("We propose a planner for Corrective Retrieval Augmented Generation (CRAG).", False),
    ("Evaluations on the CRAG benchmark demonstrate gains.", False),
])
def test_abstracts_that_introduce_a_name(abstract, own):
    assert names.introduces(abstract, "CRAG") is own


def test_the_right_paper_is_picked(monkeypatch):
    monkeypatch.setattr(names, "best_scores", lambda targets, texts: [float("Corrective" in t) for t in texts])
    papers = [paper("CRAG -- Comprehensive RAG Benchmark"), paper("Better than CRAG"), paper("A ConvNet for the 2020s"),
              paper("Corrective Retrieval Augmented Generation", "We propose CRAG."), paper("Deep Residual Learning")]
    named = [{"name": "CRAG", "title": "CRAG: a made-up title"}, {"name": "ResNet", "title": "Deep Residual Learning"},
             {"name": "ConvNeXt", "title": "ConvNeXt: A ConvNet for the 2020s"}, {"name": "HyDE", "title": ""}]
    assert names.find_named("How does CRAG correct retrieval?", named, papers) == [3, 4, 2]


def test_ordinary_words_and_unrelated_papers_are_not_named(monkeypatch):
    monkeypatch.setattr(names, "best_scores", lambda targets, texts: [-8.0 for _ in texts])
    papers = [paper("Faster training", "We propose dropout with many samples."), paper("BERT: earthquake response")]
    named = [{"name": "Dropout", "title": "Dropout: A Simple Way"}, {"name": "BERT", "title": ""}]
    assert names.find_named("Does Dropout help BERT?", named, papers) == []


def test_known_papers_need_the_exact_title_and_all_but_the_first_a_close_topic(monkeypatch):
    known = names.with_known([{"name": "LoRA", "title": "LoRA: Low-Rank"}], ["LoRA: Low-Rank", " ", "Lost in the Middle", "Made Up"])
    assert known[1:] == [{"name": "", "title": "Lost in the Middle", "sure": True}, {"name": "", "title": "Made Up", "sure": False}]
    papers = [paper("Lost in the Middle of Mars"), paper("Lost in the Middle"), paper("Made Up")]
    monkeypatch.setattr(names, "best_scores", lambda targets, texts: [2.0 for _ in texts])
    assert names.find_named("Do models use the middle of a long input?", known[1:], papers) == [1, 2]
    monkeypatch.setattr(names, "best_scores", lambda targets, texts: [-8.0 for _ in texts])
    assert names.find_named("Do models use the middle of a long input?", known[1:], papers) == [1]
