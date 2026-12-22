"""Step 9: screen the passages and write a cited review, or quote the papers when there is no language model."""

import logging

from langsmith.utils import ContextThreadPoolExecutor

from .. import llm
from ..checks import quote_review
from ..guardrails import clean_review, screen_passages
from ..state import State

log = logging.getLogger(__name__)


def write(state: State) -> State:
    evidence, notes = state["evidence"], []
    if llm.available() and not state.get("quotes_only") and evidence:
        try:
            result, evidence, dropped = write_screened(state)
            if dropped:
                notes = [f"Left out {dropped} passage{'s' * (dropped > 1)} containing text that looks like instructions to an AI."]
            if review := clean_review(result.review).strip():
                return {"review": review, "evidence": evidence, "unanswered": result.unanswered, "remarks": result.notes,
                        "notes": notes}
        except Exception:
            log.exception("Writing with the language model failed")
        notes = [*notes, "The language model could not write a review, so key passages are quoted instead."]
    themes, unanswered = quote_review(state["aspects"], evidence)
    return {"review": "", "evidence": evidence, "themes": themes, "unanswered": unanswered, "notes": notes}


def write_screened(state: State) -> tuple[llm.Review, list[dict], int]:
    """Write while the passages are screened. If any is dropped, that draft is thrown away and written again without it."""
    question, aspects, evidence = state["question"], state["aspects"], state["evidence"]
    with ContextThreadPoolExecutor(max_workers=2) as pool:
        screening = pool.submit(screen_passages, evidence)
        draft = pool.submit(llm.write_review, question, aspects, evidence)
        kept = screening.result()
        if len(kept) == len(evidence):
            return draft.result(), evidence, 0
    return llm.write_review(question, aspects, kept), kept, len(evidence) - len(kept)
