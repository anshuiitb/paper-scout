"""Finds the papers a question names, such as "Self-RAG", even when their titles never use that name.

1. Names come from the question itself, and from the planning model, which also knows many original titles:
   ResNet is "Deep Residual Learning for Image Recognition".
2. Each title, or the name if the title is unknown, gets its own search. A title the model made up finds nothing, so it does no harm.
3. A result counts as the named paper if its title says so, or if its abstract introduces the name.
4. Several papers can share a name (at least four are called CRAG), so the one closest to the question wins.

A question can also describe a paper without naming it. The planning model then suggests titles, which count only if a paper
with exactly that title is found. All but the first must also be close to the question.
"""

import re

from . import config
from .ranking import best_scores
from .sources import Paper
from .text import WORD, normalize_title, squash, unique

QUOTED = re.compile(r"[\"\u201c]([^\"\u201c\u201d]{4,200})[\"\u201d]")
# Fields and tools, not single papers. Searching for them alone finds nothing useful.
TOO_BROAD = {"ai", "ml", "nlp", "llm", "llms", "rag", "gpu", "gpus", "api", "dna", "rna", "mrna", "mri", "usa", "uk", "eu",
             "crispr", "covid-19"}
SAME_NAME = 4  # how many papers sharing a name are compared


def distinctive(word: str) -> bool:
    """Written like a name (LoRA, BERT), and not like an ordinary word that may also be one (Adam, dropout)."""
    return sum(c.isupper() for c in word) >= 2


def names_in(question: str) -> list[str]:
    """Paper titles in quotes, and method names such as Self-RAG or LoRA, that the question mentions."""
    titles = [squash(t) for t in QUOTED.findall(question)]
    words = [w for w in WORD.findall(QUOTED.sub(" ", question)) if distinctive(w)]
    return unique(titles + [w for w in words if w.lower() not in TOO_BROAD])


def with_titles(question: str, suggested: list[tuple[str, str]] = ()) -> list[dict]:
    """The named papers as {"name", "title"}. `suggested` comes from the model, so names the question lacks are ignored."""
    named = {name.lower(): {"name": name, "title": ""} for name in names_in(question)}
    for name, title in suggested:
        name, title = squash(name), squash(title)
        if name and name.lower() not in TOO_BROAD and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", question, re.I):
            named.setdefault(name.lower(), {"name": name, "title": ""})["title"] = title
    # A name without a title that is not written like one ("Adam") is probably an ordinary word.
    written = {n.lower() for n in names_in(question)}
    kept = [n for key, n in named.items() if n["title"] or key in written]
    return sorted(kept, key=lambda n: not n["title"])[:config.MAX_NAMED]  # those with a title are the surest


def with_known(named: list[dict], titles: list[str]) -> list[dict]:
    """Adds papers the model knows about. They have no name, because the question does not mention them."""
    have = {normalize_title(n["title"]) for n in named}
    new = [t for t in unique([squash(t) for t in titles]) if t and normalize_title(t) not in have]
    # The first is the surest. An original paper may describe its idea in words so different from the question that
    # comparing the two would reject it.
    return named + [{"name": "", "title": t, "sure": i == 0} for i, t in enumerate(new[:config.MAX_KNOWN])]


def add_searches(named: list[dict], queries: list[str]) -> list[str]:
    """Search for each title, or for the name if the title is unknown, and always keep room for the planned searches."""
    own = [n["title"] or n["name"] for n in named]
    return unique(own[:config.MAX_SEARCHES - min(3, len(queries))] + queries)[:config.MAX_SEARCHES]


def has_title(paper: Paper, named: dict) -> bool:
    """Whether this is the title the model gave, which sometimes puts the name in front of the real one."""
    title = named["title"]
    short = re.sub(rf"^{re.escape(named['name'])}\s*:\s*", "", title, flags=re.I)
    return bool(title) and normalize_title(paper["title"]) in (normalize_title(title), normalize_title(short))


def is_called(title: str, name: str) -> bool:
    """ "Self-RAG: Learning to Retrieve" is called Self-RAG. "Better than Self-RAG" is not."""
    return normalize_title(name) in (normalize_title(title), normalize_title(re.split(r":| [-\u2013\u2014]+ ", title)[0]))


def introduces(abstract: str, name: str) -> bool:
    """Whether the abstract presents the name as its own: "we propose Corrective Retrieval Augmented Generation (CRAG)"."""
    ours = r"\b(?:we|our|this (?:paper|work|study|article))\b[^.;]{0,120}?"
    verb = ours + r"\b(?:propos|introduc|present|develop|design|describ|build|call|nam|term|dub)\w*\s+"
    # Words like "for" would mean the name belongs to something the paper only uses.
    full_name = r"(?:(?!(?:for|with|using|on|in|to|by|based|from)\b)[\w'\u2019-]+\s+){1,9}\(\s*NAME\s*\)(?!\s*-?based)"
    pattern = rf"{verb}(?:(?:it|this|our|the|a|an|method|model|approach|framework)\s+)*(?:NAME(?![\w-])|{full_name})"
    return bool(re.search(pattern.replace("NAME", re.escape(name)), re.sub(r"\\[a-z]+\{([^}]*)\}|[*_]", r"\1", abstract), re.I))


def closeness(question: str, papers: list[Paper], options: list[int]) -> list[float]:
    return best_scores([question], [f"{papers[i]['title']}. {papers[i]['abstract']}" for i in options])


def find_named(question: str, named: list[dict], papers: list[Paper]) -> list[int]:
    """The position in `papers` of each paper the question names or describes, if it was found."""
    found = []
    for name in named:
        if exact := [i for i, p in enumerate(papers) if has_title(p, name)]:
            if name["name"] or name.get("sure") or closeness(question, papers, exact[:1])[0] > config.RELEVANT_IF_NAMED:
                found.append(exact[0])
            continue
        if not name["name"]:
            continue
        options = [i for i, p in enumerate(papers) if is_called(p["title"], name["name"])
                   or distinctive(name["name"]) and introduces(p["abstract"], name["name"])][:SAME_NAME]
        if options:
            score, best = max(zip(closeness(question, papers, options), options))
            if score > config.RELEVANT_IF_NAMED:  # below that it only shares the name
                found.append(best)
    return unique(found)
