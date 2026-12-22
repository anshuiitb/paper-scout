"""Checks a written review against its sources, and builds the quoted review used without a language model."""

import re

from . import config
from .models import rerank
from .text import keywords, order, similarity, split_sentences, squash, unique

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
CITATION_AFTER_STOP = re.compile(r"([.!?])\s*((?:\[\d[\d,\s]*\]\s*)+)")


def cited_ids(text: str) -> list[int]:
    return unique(int(n) for group in CITATION.findall(text) for n in group.split(","))


def review_sentences(review: str) -> list[dict]:
    """Sentences of the review with the excerpts each one cites. Headings are skipped."""
    out = []
    for line in review.splitlines():
        line = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", line)
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        # "Claim. [1]" means the same as "Claim [1]."
        line = CITATION_AFTER_STOP.sub(r" \2\1 ", line)
        out += [{"text": s, "ids": cited_ids(s)} for s in split_sentences(line) if keywords(CITATION.sub("", s))]
    return out


def numbers(text: str) -> set[float]:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", CITATION.sub("", text))
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}


def check_claims(review: str, evidence: list[dict]) -> list[dict]:
    """A sentence passes when an excerpt it cites matches it and contains every number it states."""
    claims = review_sentences(review)
    pairs, owners = [], []
    for i, claim in enumerate(claims):
        claim["ids"] = [n for n in claim["ids"] if 1 <= n <= len(evidence)]
        plain = squash(re.sub(r"[*_`]", "", CITATION.sub("", claim["text"])))
        for n in claim["ids"]:
            pairs.append((plain, evidence[n - 1]["text"]))
            owners.append(i)
    best = [float("-inf")] * len(claims)
    for i, score in zip(owners, rerank(pairs) if pairs else []):
        best[i] = max(best[i], score)

    for claim, score in zip(claims, best):
        cited = " ".join(f"{evidence[n - 1]['paper']['title']} {evidence[n - 1]['text']}" for n in claim["ids"])
        missing = sorted(numbers(claim["text"]) - numbers(cited))
        if not claim["ids"]:
            claim["reason"] = ("It cites a passage that does not exist." if cited_ids(claim["text"])
                               else "It has no citation.")
        elif missing:
            claim["reason"] = f"{', '.join(f'{n:g}' for n in missing)} does not appear in the cited passage."
        elif score < config.SUPPORTED:
            claim["reason"] = "The cited passage does not clearly say this."
        else:
            claim["reason"] = ""
        claim["ok"] = not claim["reason"]
    return claims


def quote_review(aspects: list[str], evidence: list[dict], per_aspect: int = 4) -> tuple[list[dict], list[str]]:
    """The best sentences for each aspect, quoted word for word. Returns (themes, unanswered aspects)."""
    sentences = {}
    for i, e in enumerate(evidence, 1):
        for s in split_sentences(e["text"]):
            if 50 < len(s) < 480 and len(keywords(s)) > 5 and re.search(r"[.!?][\"')\]]?$", s):
                sentences.setdefault(s, i)
    items = list(sentences.items())
    scores = rerank([(a, s) for a in aspects for s, _ in items]) if items else []

    used, themes, unanswered = [], [], []
    for a, aspect in enumerate(aspects):
        row = scores[a * len(items):(a + 1) * len(items)]
        picked, per_paper = [], {}
        for i in order(row):
            if len(picked) == per_aspect or row[i] < config.RELEVANT:
                break
            text, n = items[i]
            paper = evidence[n - 1]["paper"]["id"]
            if per_paper.get(paper, 0) >= 2 or any(similarity(text, u) > 0.5 for u in used):
                continue
            per_paper[paper] = per_paper.get(paper, 0) + 1
            picked.append({"text": text, "id": n})
            used.append(text)
        if picked:
            themes.append({"aspect": aspect, "quotes": picked})
        else:
            unanswered.append(aspect)
    return themes, unanswered
