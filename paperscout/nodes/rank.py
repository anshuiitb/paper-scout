"""Step 5: put the papers that best match the question first."""

from .. import config
from ..index import fetch_ahead
from ..ranking import best_scores, targets_for
from ..state import State
from ..text import bm25, fuse, order


def rank(state: State) -> State:
    papers, targets = state["papers"], targets_for(state)
    abstracts = [f"{p['title']}. {p['abstract']}" for p in papers]
    # Keyword scores are nearly free, so they decide which abstracts the slower model reads.
    keep = order(fuse([bm25(t, abstracts) for t in targets]))[:config.PAPERS_TO_SCORE]
    scores = best_scores(targets, [abstracts[i] for i in keep])
    ranked = [{**papers[keep[i]], "score": scores[i]} for i in order(scores)[:config.PAPERS_SHOWN]]
    fetch_ahead(ranked[:config.PAPERS_PRESELECTED])
    return {"papers": ranked}
