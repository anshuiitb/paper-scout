"""Step 4: look for papers in every source at once."""

from ..sources import search_papers
from ..state import State


def search(state: State) -> State:
    papers, failed = search_papers(state["queries"])
    notes = [f"{' and '.join(failed)} did not respond, so results come from the other sources."] if failed else []
    return {"papers": papers, "notes": notes}
