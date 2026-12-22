"""Step 9: leave out passages that try to give the AI instructions, before the writer sees them."""

from .. import llm
from ..guardrails import screen_passages
from ..state import State


def screen(state: State) -> State:
    if not llm.available() or state.get("quotes_only") or not state["evidence"]:
        return {}
    kept = screen_passages(state["evidence"])
    dropped = len(state["evidence"]) - len(kept)
    if not dropped:
        return {}
    return {"evidence": kept, "notes": [f"Left out {dropped} passage{'s' * (dropped > 1)} containing text that looks like "
                                        "instructions to an AI."]}
