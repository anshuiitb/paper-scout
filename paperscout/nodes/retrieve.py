"""Step 8: keep only the passages that help answer the question.

Three stages, each slower but more accurate than the last: keywords, embeddings, cross-encoder.
"""

from collections import Counter

from .. import config
from ..index import embed_cached, search_text
from ..ranking import best_scores, targets_for
from ..state import State
from ..text import bm25, fuse, order


def pick(ranked: list[dict], size: int) -> list[dict]:
    """The best passages, with at most half from one paper so the review does not rest on a single study."""
    first, later, used = [], [], Counter()
    for passage in ranked:
        paper = passage["paper"]["id"]
        used[paper] += 1
        (first if used[paper] <= size // 2 else later).append(passage)
    return (first + later)[:size]


def retrieve(state: State) -> State:
    chunks, targets = state["chunks"], targets_for(state)
    texts = [search_text(c) for c in chunks]
    # 1. Keywords pick candidates in every paper, so one long paper cannot crowd out the rest.
    keyword = fuse([bm25(t, texts) for t in targets])
    ranked = order(keyword)
    candidates = [i for p in state["papers"]
                  for i in [j for j in ranked if chunks[j]["paper"]["id"] == p["id"]][:config.CHUNKS_PER_PAPER]]
    # 2. Embeddings add passages that match in meaning.
    vectors = embed_cached(targets + [texts[i] for i in candidates])
    meaning = vectors[:len(targets)] @ vectors[len(targets):].T
    fused = fuse([[keyword[i] for i in candidates], *meaning.tolist()])
    pool = [chunks[candidates[i]] for i in order(fused)[:config.CHUNKS_TO_RERANK]]
    # 3. The cross-encoder makes the final choice.
    scores = best_scores(targets, [search_text(c) for c in pool])
    evidence = pick([{**pool[i], "score": scores[i]} for i in order(scores)], config.EVIDENCE_SIZE)
    return {"evidence": evidence, "chunks": []}  # the rest of the text is no longer needed
