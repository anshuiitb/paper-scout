"""Step 1: refuse harmful questions and attempts to take over the AI, before anything else runs."""

from .. import llm
from ..guardrails import BLOCKED, clean_question, screen_question
from ..state import State


def guard(state: State) -> State:
    question = clean_question(state["question"])
    if not llm.available():
        return {"question": question}
    reason, screened = screen_question(question)
    if reason:
        return {"question": question, "blocked": BLOCKED[reason]}
    if not screened:  # without a safety check, no language model sees the question
        return {"question": question, "quotes_only": True,
                "notes": ["The safety check is unavailable, so this answer uses direct quotes only."]}
    return {"question": question}
