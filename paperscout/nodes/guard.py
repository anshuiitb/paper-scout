"""Step 1: refuse harmful questions and attempts to take over the AI, before anything else runs."""

import logging

from langsmith.utils import ContextThreadPoolExecutor

from .. import llm
from ..guardrails import BLOCKED, clean_question, screen_question
from ..state import State

log = logging.getLogger(__name__)
_ahead = ContextThreadPoolExecutor(max_workers=4)


def plan_ahead(question: str) -> None:
    """Start the plan early. It waits in the cache for the plan step, which only runs if the question is allowed."""
    try:
        llm.make_plan(question)
    except Exception:
        log.warning("Planning ahead failed, so the plan step will try again")


def guard(state: State) -> State:
    question = clean_question(state["question"])
    if not llm.available():
        return {"question": question}
    _ahead.submit(plan_ahead, question)
    reason, screened = screen_question(question)
    if reason:
        return {"question": question, "blocked": BLOCKED[reason]}
    if not screened:  # without a safety check, nothing a language model says is used
        return {"question": question, "quotes_only": True,
                "notes": ["The safety check is unavailable, so this answer uses direct quotes only."]}
    return {"question": question}
