"""Step 2: pause so the reader can edit the plan.

`interrupt()` stops the graph and hands its value to the page. `Command(resume=answer)` continues from here.
"""

from langgraph.types import interrupt

from ..state import State


def review_plan(state: State) -> State:
    if state.get("autopilot"):
        return {}
    answer = interrupt({"step": "plan", "aspects": state["aspects"], "queries": state["queries"]})
    return {"aspects": answer["aspects"], "queries": answer["queries"]}
