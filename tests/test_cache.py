import threading
import time

import numpy as np
import pytest

from paperscout import config, index
from paperscout.cache import Cache


def test_values_are_made_once_and_the_oldest_are_dropped():
    cache, made = Cache(2), []
    for key in "aabca":
        cache.get(key, lambda key=key: made.append(key) or key)
    assert made == ["a", "b", "c", "a"]


def test_values_expire(monkeypatch):
    cache = Cache(2)
    cache.get("a", lambda: 1)
    monkeypatch.setattr(config, "CACHE_SECONDS", 0)
    assert cache.get("a", lambda: 2) == 2


def test_errors_and_unwanted_values_are_not_stored():
    cache = Cache(2)
    with pytest.raises(ZeroDivisionError):
        cache.get("a", lambda: 1 / 0)
    assert cache.get("a", lambda: 1, keep=lambda v: False) == 1 and cache.get("a", lambda: 2) == 2


def test_two_visitors_share_one_request():
    cache, made = Cache(2), []
    def slow():
        time.sleep(0.1)
        made.append(1)
        return "x"
    threads = [threading.Thread(target=cache.get, args=("a", slow)) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert made == [1]


def test_only_new_text_is_embedded(monkeypatch):
    seen = []
    monkeypatch.setattr(index, "embed", lambda texts: seen.append(texts) or np.ones((len(texts), 3)))
    index.vectors.clear()
    index.embed_cached(["a", "b"])
    assert index.embed_cached(["b", "c", "c"]).shape == (3, 3) and seen == [["a", "b"], ["c"]]
    index.vectors.clear()


def test_a_paper_that_failed_to_open_is_tried_again(monkeypatch):
    calls = []
    monkeypatch.setattr(index, "fetch_sections", lambda p: (calls.append(p), ([], len(calls) > 1))[1])
    index.papers.clear()
    assert [index.paper_chunks({"id": "x"})[1] for _ in range(3)] == [False, True, True] and len(calls) == 2
    index.papers.clear()
