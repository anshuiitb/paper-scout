"""Turns a finished state into BibTeX and a Markdown file."""

import re
import unicodedata

from .text import keywords, squash


def _tex(text: str) -> str:
    return re.sub(r"([&%$#_])", r"\\\1", squash(text).replace("\\", ""))


def _key(paper: dict) -> str:
    last = (paper["authors"] or ["anon"])[0].split()[-1:] or ["anon"]
    last = re.sub(r"[^A-Za-z]", "", unicodedata.normalize("NFD", last[0])).lower() or "anon"
    word = re.sub(r"[^a-z0-9]", "", (keywords(paper["title"]) or ["paper"])[0]) or "paper"
    return f"{last}{paper['year'] or 'nd'}{word}"


def bibtex(papers: list[dict]) -> str:
    entries, seen = [], {}
    for p in papers:
        key = _key(p)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            key += chr(95 + seen[key])  # 2 -> a, 3 -> b
        arxiv = p.get("arxiv_id")
        fields = {
            "title": f"{{{_tex(p['title'])}}}", "author": " and ".join(map(_tex, p["authors"])), "year": p["year"],
            "journal": _tex(p["venue"]), "eprint": arxiv, "archivePrefix": arxiv and "arXiv",
            "doi": p.get("doi"), "url": p["url"],
        }
        body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items() if v)
        entries.append(f"@{'misc' if arxiv else 'article'}{{{key},\n{body}\n}}")
    return "\n\n".join(entries) + "\n"


def authors(paper: dict) -> str:
    names = paper["authors"]
    who = f"{names[0]} et al." if len(names) > 3 else ", ".join(names)
    return ", ".join(filter(None, [who, paper["year"], paper["venue"]]))


def markdown(state: dict) -> str:
    out = [f"# {state['question']}"]
    if state.get("review"):
        out.append(state["review"])
    for theme in state.get("themes") or []:
        out += [f"## {theme['aspect']}", *(f"> {q['text']} [{q['id']}]" for q in theme["quotes"])]
    if state.get("unanswered"):
        out += ["## Not answered by these papers", "\n".join(f"- {u}" for u in state["unanswered"])]
    failed = [c for c in state.get("claims") or [] if not c["ok"]]
    if failed:
        out += ["## Sentences to double-check", "\n".join(f"- {c['text']} ({c['reason']})" for c in failed)]
    if state.get("remarks"):
        out.append(state["remarks"])
    out += ["## Passages cited", *(f"[{i}] {e['paper']['title']}, {e['heading']}. {e['paper']['url']}"
                                   for i, e in enumerate(state["evidence"], 1))]
    return "\n\n".join(out) + "\n"
