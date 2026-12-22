"""Step 4b: add shorter queries when the first search found too little. Runs at most once."""

from ..state import State
from ..text import broaden


def widen(state: State) -> State:
    extra = broaden(state["queries"])
    notes = [f"Few papers matched, so I also searched for: {'; '.join(extra)}."] if extra else []
    return {"queries": state["queries"] + extra, "widened": True, "notes": notes}
