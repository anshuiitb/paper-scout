"""Step 5: put the papers that best match the question first."""

from .. import config
from ..index import fetch_ahead
from ..names import find_named
from ..ranking import best_scores, targets_for
from ..state import State
from ..text import bm25, fuse, order


def rank(state: State) -> State:
    papers, targets = state["papers"], targets_for(state)
    abstracts = [f"{p['title']}. {p['abstract']}" for p in papers]
    # Keyword scores are nearly free, so they decide which abstracts the slower model reads.
    named = find_named(state["question"], state.get("named", []), papers)
    others = [i for i in order(fuse([bm25(t, abstracts) for t in targets])) if i not in named]
    keep = [*named, *others][:max(config.PAPERS_TO_SCORE, len(named) + 3)]
    scores = best_scores(targets, [abstracts[i] for i in keep])
    first = range(len(named))  # papers the question names lead the list
    ranked = [{**papers[keep[i]], "score": scores[i], "named": i in first}
              for i in [*first, *(i for i in order(scores) if i not in first)][:config.PAPERS_SHOWN]]
    fetch_ahead(ranked[:config.PAPERS_PRESELECTED])
    return {"papers": ranked}
