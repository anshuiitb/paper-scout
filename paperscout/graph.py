"""The research agent as a LangGraph graph: which step follows which.

The steps themselves are in nodes/, one per file, and the data they share is in state.py.
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from . import config
from .nodes.check import check
from .nodes.guard import guard
from .nodes.plan import plan
from .nodes.rank import rank
from .nodes.read import read
from .nodes.retrieve import retrieve
from .nodes.review_papers import review_papers
from .nodes.review_plan import review_plan
from .nodes.revise import revise
from .nodes.screen import screen
from .nodes.search import search
from .nodes.widen import widen
from .nodes.write import write
from .state import State


# ---------- Routing: decides the next step when there is a choice ----------

def after_guard(state: State) -> str:
    return END if state.get("blocked") else "plan"


def after_review_plan(state: State) -> str:
    return END if state.get("blocked") else "search"


def after_search(state: State) -> str:
    if len(state["papers"]) < config.MIN_PAPERS and not state.get("widened"):
        return "widen"
    return "rank" if state["papers"] else END


def after_write(state: State) -> str:
    return "check" if state["review"] else END


def after_check(state: State) -> str:
    return END if all(c["ok"] for c in state["claims"]) else "revise"


def build_graph(checkpointer=None):
    graph = StateGraph(State)
    for node in (guard, plan, review_plan, search, widen, rank, review_papers, read, retrieve, screen, write, check, revise):
        graph.add_node(node.__name__, node)

    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", after_guard, ["plan", END])
    graph.add_edge("plan", "review_plan")
    graph.add_conditional_edges("review_plan", after_review_plan, ["search", END])
    graph.add_conditional_edges("search", after_search, ["widen", "rank", END])
    graph.add_edge("widen", "search")
    graph.add_edge("rank", "review_papers")
    graph.add_edge("review_papers", "read")
    graph.add_edge("read", "retrieve")
    graph.add_edge("retrieve", "screen")
    graph.add_edge("screen", "write")
    graph.add_conditional_edges("write", after_write, ["check", END])
    graph.add_conditional_edges("check", after_check, ["revise", END])
    graph.add_edge("revise", END)
    # The checkpointer stores the state while the graph waits for the reader.
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
