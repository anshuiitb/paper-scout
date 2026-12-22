from paperscout import text as t


def test_splits_a_question_and_names_the_topic():
    plan = t.simple_plan("How does Self-RAG decide when to retrieve, and how does it compare to standard RAG?")
    assert plan["aspects"] == ["How does Self-RAG decide when to retrieve", "How does Self-RAG compare to standard RAG"]
    assert len({tuple(sorted(q.split())) for q in plan["queries"]}) == len(plan["queries"])


def test_topic_without_an_acronym():
    assert t.split_aspects("What causes hallucination in language models, and how can it be detected?")[1] == \
        "How can hallucination be detected"


def test_odd_questions_still_give_a_plan():
    assert t.simple_plan("what is it") == {"aspects": ["what is it"], "queries": ["what is it"]}
    assert t.simple_plan("CRISPR")["queries"] == ["crispr"]


def test_names_in_a_question():
    assert t.names_in("How does Self-RAG's design compare to standard RAG and LoRA?") == ["Self-RAG", "LoRA"]
    assert t.names_in('What does "Attention Is All You Need" say?') == ["Attention Is All You Need"]
    assert t.names_in("What causes hallucination in LLMs?") == []
    assert t.is_named("SELF-RAG: Learning to Retrieve", "Self-RAG")
    assert not t.is_named("Better than Self-RAG: a study", "Self-RAG")


def test_broaden():
    assert t.broaden(["self-adaptive rag critique tokens"]) == ["self-adaptive rag", "critique tokens"]


def test_sentences_survive_abbreviations_and_decimals():
    assert t.split_sentences("Asai et al. Show 54.9 accuracy. It beats e.g. Llama. Done!") == \
        ["Asai et al. Show 54.9 accuracy.", "It beats e.g. Llama.", "Done!"]


def test_chunks_keep_every_sentence():
    sentences = [f"Sentence number {i} says something moderately long about retrieval." for i in range(40)]
    chunks = t.chunk_sections([{"heading": "H", "paragraphs": [" ".join(sentences)]}])
    assert len(chunks) > 2 and all(len(c["text"]) < 1100 for c in chunks)
    assert all(any(s in c["text"] for c in chunks) for s in sentences)


def test_ranking():
    scores = t.bm25("reflection tokens", ["cats sit", "reflection tokens guide retrieval", "tokens cost money"])
    assert t.order(scores) == [1, 2, 0]
    assert t.order(t.fuse([scores, scores]))[0] == 1


def test_keyword_search_matches_other_forms_of_a_word():
    assert t.stem("retrieving") == t.stem("retrieved") == t.stem("retrieves")
    assert t.bm25("fine-tuning models", ["we tuned the model", "cats sit"])[0] > 0
