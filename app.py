"""PaperScout's web page. Run it with: streamlit run app.py"""

import logging
import re
import uuid

import streamlit as st
from langgraph.types import Command

from paperscout import config, llm
from paperscout.checks import CITATION
from paperscout.graph import build_graph
from paperscout.guardrails import clean_question
from paperscout.limits import Limits
from paperscout.report import authors, bibtex, markdown
from paperscout.text import squash

log = logging.getLogger("app")

EXAMPLES = [
    "How does Self-RAG decide when to retrieve, and how does it compare to standard RAG?",
    "What causes hallucination in large language models, and how can it be detected?",
    "How accurate is CRISPR base editing, and what causes off-target effects?",
]
# Shown while the node after the one that just finished is running.
PROGRESS = {
    "guard": "Checking the question", "plan": "Planning the search", "search": "Searching arXiv and Europe PMC", "widen": "Widening the search",
    "rank": "Scoring papers against your question", "read": "Reading the papers", "retrieve": "Finding relevant passages",
    "write": "Writing the answer", "check": "Checking claims against their sources", 
    "revise": "Fixing unsupported claims",
}

st.set_page_config("PaperScout", "icon.svg", layout="centered")
state = st.session_state


@st.cache_resource
def shared():
    """One graph and one set of limits for every visitor."""
    return build_graph(), Limits()


graph, limits = shared()


def visitor() -> str:
    """The visitor's address. Cloudflare, which sits in front of Render, sets this header, so it cannot be faked there."""
    return str(st.context.headers.get("Cf-Connecting-Ip") or st.context.ip_address or "local")


def plain(text: str) -> str:
    """Escape text from papers so Markdown shows it literally."""
    return re.sub(r"([\\`*_{}\[\]<>#$~|:!])", r"\\\1", text)


def linked(review: str) -> str:
    """Turn [3] into a link to passage 3. Images are dropped, and $ is escaped so prices are not read as maths."""
    review = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", review).replace("$", r"\$")
    return CITATION.sub(lambda m: " ".join(f"[\\[{n.strip()}\\]](#passage-{n.strip()})" for n in m[1].split(",")), review)


# ---------- Running the graph ----------

def describe(node: str, update: dict) -> str | None:
    """One line about what a node did, for the progress box."""
    match node:
        case "plan":
            return f"Planned {len(update['queries'])} searches"
        case "search":
            return f"Found {len(update['papers'])} papers"
        case "rank":
            return f"Picked the {len(update['papers'])} best matches"
        case "read":
            full = sum(p["full_text"] for p in update["papers"])
            return f"Read {len(update['papers'])} papers, {full} in full"
        case "retrieve":
            return f"Kept {len(update['evidence'])} passages"
        case "check":
            return f"{sum(c['ok'] for c in update['claims'])} of {len(update['claims'])} sentences passed the check"
        case "revise":
            return f"After fixes, kept {len(update['claims'])} sentences and left out {len(update['removed'])}"


def advance(value, first: str) -> None:
    """Run the graph until it pauses or finishes, showing progress."""
    thread = {"configurable": {"thread_id": state.thread}, "run_name": "paperscout", "tags": ["app"]}
    state.pop("pause", None)
    with st.status("Waiting for a free place", expanded=True) as status:
        if not limits.slots.acquire(timeout=120):
            graph.checkpointer.delete_thread(state.thread)
            state.failed = True
            st.rerun()
        status.update(label=PROGRESS[first])
        try:
            for kind, data in graph.stream(value, thread, stream_mode=["tasks", "updates"]):
                if kind == "tasks" and "input" in data and data["name"] in PROGRESS:
                    status.update(label=PROGRESS[data["name"]])
                elif kind == "updates":
                    if "__interrupt__" in data:
                        state.pause = data["__interrupt__"][0].value
                    else:
                        for node, update in data.items():
                            if line := describe(node, update or {}):
                                st.write(line)
            if "pause" not in state:
                state.result = graph.get_state(thread).values
                graph.checkpointer.delete_thread(state.thread)
        except Exception:
            log.exception("Run failed")
            graph.checkpointer.delete_thread(state.thread)
            state.failed = True
        finally:
            limits.slots.release()
    st.rerun()


def start(question: str, autopilot: bool) -> None:
    if minutes := limits.start(visitor()):
        st.error(f"The hourly limit has been reached. Try again in {minutes} minutes.")
        return
    state.question, state.thread = question, uuid.uuid4().hex
    limits.forget_old(state.thread, graph.checkpointer.delete_thread)
    advance({"question": question, "autopilot": autopilot}, "guard")


def reset() -> None:
    if "thread" in state:
        graph.checkpointer.delete_thread(state.thread)
    state.clear()


# ---------- Pages ----------

def ask_page() -> None:
    st.title("Ask the literature.")
    st.write("PaperScout finds papers, reads them, and answers with passages you can check.")
    # The value is set here and not in the widget, so the example buttons can fill it in.
    with st.form("ask", border=False):
        question = st.text_area("Research question", key="draft", max_chars=600, height=110, placeholder=EXAMPLES[0])
        autopilot = st.checkbox("Skip the approval steps")
        submitted = st.form_submit_button("Find papers", type="primary")
    if submitted:
        if question := clean_question(question):
            start(question, autopilot)
        else:
            st.error("Enter a question first.")
    st.caption("Try one of these")
    for example in EXAMPLES:
        st.button(example, on_click=lambda e=example: state.update(draft=e), type="tertiary")


def plan_page(pause: dict) -> None:
    st.subheader("Check the plan")
    st.caption("Edit anything that looks off before the search starts.")
    with st.form("plan"):
        aspects = st.text_area("Questions to answer, one per line", "\n".join(pause["aspects"]), height=130)
        queries = st.text_area("Searches to run, one per line", "\n".join(pause["queries"]), height=150)
        submitted = st.form_submit_button("Search for papers", type="primary")
    if submitted:
        answer = {"aspects": [s for a in aspects.splitlines() if (s := squash(a))][:5],
                  "queries": [s for q in queries.splitlines() if (s := squash(q))][:config.MAX_SEARCHES]}
        if answer["aspects"] and answer["queries"]:
            advance(Command(resume=answer), "search")
        else:
            st.error("Keep at least one question and one search.")


def papers_page(pause: dict) -> None:
    st.subheader("Choose what to read")
    st.caption(f"Best matches come first. Choose up to {config.MAX_PAPERS}.")
    chosen = []
    with st.form("papers"):
        for paper in pause["papers"]:
            if st.checkbox(f"**{plain(paper['title'])}**", paper["id"] in pause["chosen"], key=paper["id"]):
                chosen.append(paper["id"])
            st.caption(plain(authors(paper)))
            with st.expander("Abstract"):
                st.write(plain(paper["abstract"]))
                st.link_button("Open paper", paper["url"])
        submitted = st.form_submit_button("Read these papers", type="primary")
    if submitted:
        if 0 < len(chosen) <= config.MAX_PAPERS:
            advance(Command(resume=chosen), "read")
        else:
            st.error(f"Choose between 1 and {config.MAX_PAPERS} papers.")


def result_page(result: dict) -> None:
    if result.get("blocked"):
        st.warning(result["blocked"])
        return
    for note in result.get("notes") or []:
        st.info(note)
    if not result["papers"]:
        st.warning("No papers matched. Try simpler search terms.")
        return

    claims = result.get("claims") or []
    removed = result.get("removed") or []
    with st.container(border=True):
        if result.get("review"):
            st.markdown(linked(result["review"]))
        for theme in result.get("themes") or []:
            st.subheader(plain(theme["aspect"]), anchor=False)
            for quote in theme["quotes"]:
                paper = result["evidence"][quote["id"] - 1]["paper"]
                st.markdown(f"> {plain(quote['text'])} [\\[{quote['id']}\\]](#passage-{quote['id']})  \n"
                            f"> :small[:gray[{plain(paper['title'])} ({paper['year']})]]")
        if result.get("unanswered"):
            st.markdown("**Not answered by these papers**\n\n" + "\n".join(f"- {plain(u)}" for u in result["unanswered"]))
        if result.get("remarks"):
            st.caption(plain(result["remarks"]))

    if claims and not result.get("compared"):
        st.write("The sentences above passed only the quick check of topics and figures. Their meaning was not compared "
                 "with the sources, so read the source before relying on a claim.")
    elif claims:
        st.write("Every sentence above passed the source check. The check is automatic and can miss things, so read "
                 "the source before relying on a claim.")
    else:
        st.write("These are direct quotes from the papers.")
    if removed:
        with st.expander(f"Left out: {len(removed)} sentence{'s' * (len(removed) > 1)} that failed the source check"):
            for claim in removed:
                st.markdown(f"- {linked(claim['text'])}  \n  :red[{plain(claim['reason'])}]")

    references = bibtex(result["papers"])
    left, middle, right = st.columns(3)
    left.download_button("Download review", markdown(result), "review.md", on_click="ignore", width="stretch")
    middle.download_button("Download BibTeX", references, "references.bib", on_click="ignore", width="stretch")
    right.button("New question", on_click=reset, key="new", width="stretch")

    st.header("Passages", anchor=False)
    quotes = {q["id"]: [] for t in result.get("themes") or [] for q in t["quotes"]}
    for theme in result.get("themes") or []:
        for quote in theme["quotes"]:
            quotes[quote["id"]].append(quote["text"])
    for i, passage in enumerate(result["evidence"], 1):
        st.subheader(f"{i}. {plain(passage['paper']['title'])}", anchor=f"passage-{i}")
        st.caption(plain(f"{authors(passage['paper'])}. Section: {passage['heading']}"))
        text = plain(passage["text"])
        for quote in quotes.get(i, []):
            text = text.replace(plain(quote), f":yellow-background[{plain(quote)}]")
        st.markdown(text)
        st.markdown(f"[Open paper]({passage['paper']['url']})")

    st.header("Papers read", anchor=False)
    for paper in result["papers"]:
        kind = "Full text" if paper["full_text"] else "Abstract only"
        st.markdown(f"- [{plain(paper['title'])}]({paper['url']})  \n  :small[{plain(authors(paper))}. {kind}]")
    with st.expander("BibTeX"):
        st.code(references, language="bibtex")


if "question" not in state:
    ask_page()
else:
    st.header(plain(state.question), anchor=False)
    if state.get("failed"):
        st.error("Something went wrong while researching this question. Try again in a minute.")
        st.button("Start over", on_click=reset)
    elif "result" in state:
        result_page(state.result)
        if not state.result.get("papers") or state.result.get("blocked"):
            st.button("New question", on_click=reset)
    elif "pause" in state:
        {"plan": plan_page, "papers": papers_page}[state.pause["step"]](state.pause)
        st.button("Cancel", on_click=reset)
    else:  # the visitor reloaded mid-run
        reset()
        st.rerun()

if not llm.available():
    st.caption("No language model is connected, so answers are direct quotes.")
