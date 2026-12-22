"""Step 10: write a cited review, or quote the papers when there is no language model."""

import logging

from .. import llm
from ..checks import quote_review
from ..guardrails import clean_review
from ..state import State

log = logging.getLogger(__name__)


def write(state: State) -> State:
    notes = []
    if llm.available() and not state.get("quotes_only") and state["evidence"]:
        try:
            result = llm.write_review(state["question"], state["aspects"], state["evidence"])
            if review := clean_review(result.review).strip():
                return {"review": review, "unanswered": result.unanswered, "remarks": result.notes}
        except Exception:
            log.exception("Writing with the language model failed")
        notes = ["The language model could not write a review, so key passages are quoted instead."]
    themes, unanswered = quote_review(state["aspects"], state["evidence"])
    return {"review": "", "themes": themes, "unanswered": unanswered, "notes": notes}
