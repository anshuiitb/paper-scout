"""Step 5: put the papers that best match the question first."""

from .. import config
from ..index import fetch_ahead
from ..ranking import best_scores, targets_for
from ..sources import Paper
from ..state import State
from ..text import bm25, fuse, is_named, names_in, order


def named_papers(question: str, papers: list[Paper]) -> list[int]:
    """Position of the best match for each paper or method the question names."""
    found = (next((i for i, p in enumerate(papers) if is_named(p["title"], name)), None) for name in names_in(question))
    return [i for i in dict.fromkeys(found) if i is not None]


def rank(state: State) -> State:
    papers, targets = state["papers"], targets_for(state)
    abstracts = [f"{p['title']}. {p['abstract']}" for p in papers]
    # Keyword scores are nearly free, so they decide which abstracts the slower model reads.
    named = named_papers(state["question"], papers)
    others = [i for i in order(fuse([bm25(t, abstracts) for t in targets])) if i not in named]
    keep = [*named, *others][:config.PAPERS_TO_SCORE]
    scores = best_scores(targets, [abstracts[i] for i in keep])
    # A paper the question names goes first, unless it only shares the name and is about something else.
    first = [i for i in range(len(named)) if scores[i] > config.RELEVANT_IF_NAMED]
    ranked = [{**papers[keep[i]], "score": scores[i]}
              for i in [*first, *(i for i in order(scores) if i not in first)][:config.PAPERS_SHOWN]]
    fetch_ahead(ranked[:config.PAPERS_PRESELECTED])
    return {"papers": ranked}
