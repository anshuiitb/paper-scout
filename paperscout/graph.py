"""The research agent as a LangGraph graph.

Each node takes the state and returns the fields it changes. The two review_* nodes pause the graph with
`interrupt()` until the reader answers, and `Command(resume=...)` carries on from there.
"""

import logging
from operator import add
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from langsmith.utils import ContextThreadPoolExecutor

from . import config, llm
from .checks import check_claims, quote_review
from .models import embed, rerank
from .sources import Paper, fetch_sections, search_papers
from .text import bm25, broaden, chunk_sections, fuse, order, simple_plan

log = logging.getLogger(__name__)


class State(TypedDict, total=False):
    question: str
    autopilot: bool  # skip the two approval steps
    aspects: list[str]
    queries: list[str]
    widened: bool
    papers: list[Paper]
    chunks: list[dict]  # {"heading", "text", "paper"}
    evidence: list[dict]  # the chunks the answer is written from; citation [n] is evidence[n - 1]
    review: str  # written review, empty when quoting
    themes: list[dict]  # quoted review
    unanswered: list[str]
    remarks: str
    claims: list[dict]
    revised: bool
    notes: Annotated[list[str], add]  # messages for the reader; each node's notes are appended


def _targets(state: State) -> list[str]:
    """Score text against the question and each aspect, so a paper that answers one part well is not buried."""
    return list(dict.fromkeys([state["question"], *state["aspects"]]))[:4]


def _best_scores(targets: list[str], texts: list[str]) -> list[float]:
    flat = rerank([(q, t) for q in targets for t in texts])
    return [max(flat[i::len(texts)]) for i in range(len(texts))]


# ---------- Nodes ----------

def plan(state: State) -> State:
    if llm.available():
        try:
            result = llm.make_plan(state["question"])
            aspects = [a.strip() for a in result.aspects if a.strip()][:4]
            queries = [q.strip() for q in result.queries if q.strip()][:5]
            if aspects and queries:
                return {"aspects": aspects, "queries": queries}
        except Exception:  # any model or network failure: the simple plan still works
            log.exception("Planning with the language model failed")
        return {**simple_plan(state["question"]), "notes": ["The language model could not plan this search, so a simpler plan was used."]}
    return simple_plan(state["question"])


def review_plan(state: State) -> State:
    if state.get("autopilot"):
        return {}
    answer = interrupt({"step": "plan", "aspects": state["aspects"], "queries": state["queries"]})
    return {"aspects": answer["aspects"], "queries": answer["queries"]}


def search(state: State) -> State:
    papers, failed = search_papers(state["queries"])
    notes = [f"{' and '.join(failed)} did not respond, so results come from the other sources."] if failed else []
    return {"papers": papers, "notes": notes}


def widen(state: State) -> State:
    extra = broaden(state["queries"])
    notes = [f"Few papers matched, so I also searched for: {'; '.join(extra)}."] if extra else []
    return {"queries": state["queries"] + extra, "widened": True, "notes": notes}


def rank(state: State) -> State:
    papers, targets = state["papers"], _targets(state)
    abstracts = [f"{p['title']}. {p['abstract']}" for p in papers]
    # Keyword scores are nearly free, so they decide which abstracts the slower model reads.
    keep = order(fuse([bm25(t, abstracts) for t in targets]))[:config.PAPERS_TO_SCORE]
    scores = _best_scores(targets, [abstracts[i] for i in keep])
    return {"papers": [{**papers[keep[i]], "score": scores[i]} for i in order(scores)[:config.PAPERS_SHOWN]]}


def preselect(papers: list[Paper]) -> list[str]:
    """Ids of the papers ticked by default: relevant ones, and always the best two."""
    return [p["id"] for i, p in enumerate(papers[:config.PAPERS_PRESELECTED]) if i < 2 or p["score"] > config.RELEVANT]


def review_papers(state: State) -> State:
    chosen = preselect(state["papers"])
    if not state.get("autopilot"):
        chosen = interrupt({"step": "papers", "papers": state["papers"], "chosen": chosen})
    return {"papers": [p for p in state["papers"] if p["id"] in chosen][:config.MAX_PAPERS]}


def read(state: State) -> State:
    with ContextThreadPoolExecutor(max_workers=config.MAX_PAPERS) as pool:
        texts = list(pool.map(fetch_sections, state["papers"]))
    papers = [{**p, "full_text": full} for p, (_, full) in zip(state["papers"], texts)]
    chunks = [{**c, "paper": p} for p, (sections, _) in zip(papers, texts) for c in chunk_sections(sections)]
    return {"papers": papers, "chunks": chunks}


def retrieve(state: State) -> State:
    chunks, targets = state["chunks"], _targets(state)
    texts = [c["text"] for c in chunks]
    # 1. Keywords pick candidates in every paper, so one long paper cannot crowd out the rest.
    keyword = fuse([bm25(t, texts) for t in targets])
    ranked = order(keyword)
    candidates = [i for p in state["papers"]
                  for i in [j for j in ranked if chunks[j]["paper"]["id"] == p["id"]][:config.CHUNKS_PER_PAPER]]
    # 2. Embeddings add passages that match in meaning.
    vectors = embed(targets + [texts[i] for i in candidates])
    meaning = vectors[:len(targets)] @ vectors[len(targets):].T
    fused = fuse([[keyword[i] for i in candidates], *meaning.tolist()])
    pool = [chunks[candidates[i]] for i in order(fused)[:config.CHUNKS_TO_RERANK]]
    # 3. The cross-encoder makes the final choice.
    scores = _best_scores(targets, [c["text"] for c in pool])
    evidence = [{**pool[i], "score": scores[i]} for i in order(scores)[:config.EVIDENCE_SIZE]]
    return {"evidence": evidence, "chunks": []}  # the rest of the text is no longer needed


def write(state: State) -> State:
    notes = []
    if llm.available():
        try:
            result = llm.write_review(state["question"], state["aspects"], state["evidence"])
            if result.review.strip():
                return {"review": result.review, "unanswered": result.unanswered, "remarks": result.notes}
        except Exception:
            log.exception("Writing with the language model failed")
        notes = ["The language model could not write a review, so key passages are quoted instead."]
    themes, unanswered = quote_review(state["aspects"], state["evidence"])
    return {"review": "", "themes": themes, "unanswered": unanswered, "notes": notes}


def check(state: State) -> State:
    return {"claims": check_claims(state["review"], state["evidence"])}


def revise(state: State) -> State:
    """One attempt to fix sentences that failed the check. Kept only if fewer sentences fail afterwards."""
    failed = [c for c in state["claims"] if not c["ok"]]
    try:
        review = llm.revise_review(state["review"], failed, state["evidence"]).review
        claims = check_claims(review, state["evidence"])
        kept = sum(c["ok"] for c in claims)
        if sum(not c["ok"] for c in claims) < len(failed) and kept >= sum(c["ok"] for c in state["claims"]) * 0.8:
            return {"review": review, "claims": claims, "revised": True}
    except Exception:
        log.exception("Revising failed")
    return {"revised": True}


# ---------- Routing ----------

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
    for node in (plan, review_plan, search, widen, rank, review_papers, read, retrieve, write, check, revise):
        graph.add_node(node.__name__, node)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "review_plan")
    graph.add_edge("review_plan", "search")
    graph.add_conditional_edges("search", after_search, ["widen", "rank", END])
    graph.add_edge("widen", "search")
    graph.add_edge("rank", "review_papers")
    graph.add_edge("review_papers", "read")
    graph.add_edge("read", "retrieve")
    graph.add_edge("retrieve", "write")
    graph.add_conditional_edges("write", after_write, ["check", END])
    graph.add_conditional_edges("check", after_check, ["revise", END])
    graph.add_edge("revise", END)
    # The checkpointer stores the state while the graph waits for the reader.
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
