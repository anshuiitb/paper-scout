"""Step 2: split the question into parts and write search queries."""

import logging

from .. import llm
from ..names import add_searches, with_known, with_titles
from ..state import State
from ..text import simple_plan

log = logging.getLogger(__name__)


def plan(state: State) -> State:
    made = {"named": with_titles(state["question"]), **make(state)}
    # Extra words can push a named paper out of the results, so each name is also searched on its own.
    return {**made, "queries": add_searches(made["named"], made["queries"])}


def make(state: State) -> State:
    if llm.available() and not state.get("quotes_only"):
        try:
            result = llm.make_plan(state["question"])
            aspects = [a.strip() for a in result.aspects if a.strip()][:4]
            queries = [q.strip() for q in result.queries if q.strip()][:5]
            if aspects and queries:
                named = with_titles(state["question"], [(n.name, n.title) for n in result.named])
                return {"aspects": aspects, "queries": queries, "named": with_known(named, result.known)}
        except Exception:  # any model or network failure: the simple plan still works
            log.exception("Planning with the language model failed")
        return {**simple_plan(state["question"]), "notes": ["The language model could not plan this search, so a simpler plan was used."]}
    return simple_plan(state["question"])
