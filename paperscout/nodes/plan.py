"""Step 2: split the question into parts and write search queries."""

import logging

from .. import llm
from ..state import State
from ..text import names_in, simple_plan, unique

log = logging.getLogger(__name__)


def plan(state: State) -> State:
    made = make(state)
    # Extra words can push a named paper out of the results, so each name is also searched on its own.
    return {**made, "queries": unique(names_in(state["question"]) + made["queries"])}


def make(state: State) -> State:
    if llm.available() and not state.get("quotes_only"):
        try:
            result = llm.make_plan(state["question"])
            aspects = [a.strip() for a in result.aspects if a.strip()][:4]
            queries = [q.strip() for q in result.queries if q.strip()][:5]
            if aspects and queries:
                return {"aspects": aspects, "queries": queries}
        except Exception:  # any model or network failure: the simple plan still works
            log.exception("Planning with the language model failed")
        return {**simple_plan(state["question"]), "notes": ["The language model could not plan this search, so a simpler plan was used."]}
    return simple_plan(state["question"])
