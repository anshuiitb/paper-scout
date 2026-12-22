import numpy as np

from paperscout.models import embed, rerank


def test_reranker_prefers_the_answer_and_keeps_order():
    question = "How do reflection tokens work?"
    scores = rerank([(question, "Bananas are yellow."),
                     (question, "Reflection tokens let the model decide when to retrieve passages and judge its output.")])
    assert scores[1] > 0 > scores[0]


def test_embeddings_are_normalised_and_meaningful():
    a, b, c = embed(["a cat sat down", "a kitten was sitting", "stock prices fell sharply on Monday"])
    assert np.isclose(a @ a, 1, atol=1e-4)
    assert a @ b > a @ c
