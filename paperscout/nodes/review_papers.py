"""Step 6: pause so the reader can choose which papers to read."""

from langgraph.types import interrupt

from .. import config
from ..sources import Paper
from ..state import State


def preselect(papers: list[Paper]) -> list[str]:
    """Ids of the papers ticked by default: relevant ones, any the question names, and always the best two."""
    return [p["id"] for i, p in enumerate(papers[:config.PAPERS_PRESELECTED])
            if i < 2 or p["score"] > config.RELEVANT or p.get("named")]


def review_papers(state: State) -> State:
    chosen = preselect(state["papers"])
    if not state.get("autopilot"):
        chosen = interrupt({"step": "papers", "papers": state["papers"], "chosen": chosen})
    return {"papers": [p for p in state["papers"] if p["id"] in chosen][:config.MAX_PAPERS]}
