"""Step 3: pause so the reader can edit the plan.

`interrupt()` stops the graph and hands its value to the page. `Command(resume=answer)` continues from here.
"""

from langgraph.types import interrupt

from .. import llm
from ..guardrails import BLOCKED, MAX_PLAN, clean_question, screen_question
from ..state import State


def review_plan(state: State) -> State:
    if state.get("autopilot"):
        return {}
    answer = interrupt({"step": "plan", "aspects": state["aspects"], "queries": state["queries"]})
    edited = {key: [t for text in answer[key] if (t := clean_question(text, 300))] for key in ("aspects", "queries")}
    # Edits are new text from the reader, so they are screened like the question.
    if edited != {key: state[key] for key in edited} and llm.available() and not state.get("quotes_only"):
        reason, screened = screen_question("\n".join(edited["aspects"] + edited["queries"])[:MAX_PLAN])
        if reason:
            return {"blocked": BLOCKED[reason]}
        if not screened:
            return {**edited, "quotes_only": True,
                    "notes": ["The safety check is unavailable, so this answer uses direct quotes only."]}
    return edited
