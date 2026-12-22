"""Checks a written review against its sources, and builds the quoted review used without a language model."""

import logging
import re

from langsmith.utils import ContextThreadPoolExecutor

from . import config, llm
from .models import rerank
from .text import keywords, order, similarity, split_sentences, squash, unique

log = logging.getLogger(__name__)

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
CITATION_AFTER_STOP = re.compile(r"([.!?])\s*((?:\[\d[\d,\s]*\]\s*)+)")


def cited_ids(text: str) -> list[int]:
    return unique(int(n) for group in CITATION.findall(text) for n in group.split(","))


BULLET = re.compile(r"^\s*(?:[-*]|\d+\.)\s+")


def _sentences(line: str) -> list[str]:
    """Sentences in one line of the review. Headings and blank lines have none."""
    line = BULLET.sub("", line)
    if not line.strip() or line.lstrip().startswith("#"):
        return []
    # "Claim. [1]" means the same as "Claim [1]."
    return split_sentences(CITATION_AFTER_STOP.sub(r" \2\1 ", line))


def _is_claim(sentence: str) -> bool:
    return bool(keywords(CITATION.sub("", sentence)))


def review_sentences(review: str) -> list[dict]:
    """Sentences of the review with the excerpts each one cites."""
    return [{"text": s, "ids": cited_ids(s)} for line in review.splitlines() for s in _sentences(line) if _is_claim(s)]


def replace_sentences(review: str, new: list[str]) -> str:
    """The review with each checked sentence swapped for the one in `new`. Empty ones go, and so do empty headings."""
    new = iter(new)
    lines = []
    for line in review.splitlines():
        sentences = _sentences(line)
        if not sentences:
            lines.append(line)
            continue
        kept = [s for s in (next(new) if _is_claim(s) else s for s in sentences) if s]
        if any(map(_is_claim, kept)):
            bullet = BULLET.match(line)
            lines.append((bullet[0] if bullet else "") + " ".join(kept))
    out, has_text = [], False
    for line in reversed(lines):
        heading = line.lstrip().startswith("#")
        if not heading or has_text:
            out.append(line)
        has_text = not heading and (has_text or bool(line.strip()))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(reversed(out))).strip()


# ---------- Figures ----------

WORDS = {w: str(n) for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
NUMBER_WORD = re.compile(rf"\b(?:{'|'.join(WORDS)})\b", re.I)
LOWER = r"at least|no less than|not less than|no fewer than|not fewer than|a minimum of|more than|greater than|over|above|exceeding"
UPPER = r"at most|up to|no more than|not more than|a maximum of|fewer than|less than|under|below"
# "no less than" is listed before "less than", so the longer phrase wins.
LIMIT = re.compile(rf"\b(?:(?P<lower>{LOWER})|(?P<upper>{UPPER}))\s+(?:about |around |approximately )?(\d+(?:\.\d+)?)", re.I)


def _digits(text: str) -> str:
    """Without citations or thousands separators, and with small number words as digits."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", CITATION.sub("", text))
    return NUMBER_WORD.sub(lambda m: WORDS[m[0].lower()], text)


def numbers(text: str) -> set[float]:
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}


def limits(text: str) -> dict[float, set[str]]:
    """Which way each limit points: {3.0: {"lower"}} for "no less than 3"."""
    out = {}
    for m in LIMIT.finditer(_digits(text)):
        out.setdefault(float(m[3]), set()).add("lower" if m["lower"] else "upper")
    return out


def turned_limit(sentence: str, source: str) -> float | None:
    """A number that is a maximum in the sentence but only a minimum in the source, or the other way round."""
    theirs = limits(source)
    return next((n for n, ways in limits(sentence).items() if n in theirs and not ways & theirs[n]), None)


# ---------- Checking ----------

def check_claims(claims: list[dict], evidence: list[dict]) -> list[dict]:
    """The quick check: a sentence passes when a passage it cites is on topic and contains its figures and limits."""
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
        stated = re.sub(r"(?<=\d),(?=\d{3})", "", CITATION.sub("", claim["text"]))
        missing = sorted(numbers(stated) - numbers(_digits(cited)))
        if not claim["ids"]:
            claim["reason"] = ("It cites a passage that does not exist." if cited_ids(claim["text"])
                               else "It has no citation.")
        elif missing:
            claim["reason"] = f"{', '.join(f'{n:g}' for n in missing)} does not appear in the cited passage."
        elif (turned := turned_limit(claim["text"], cited)) is not None:
            claim["reason"] = f"It turns the limit of {turned:g} around: the source gives a minimum where this gives a maximum, or the reverse."
        elif score < config.SUPPORTED:
            claim["reason"] = "The cited passage does not clearly say this."
        else:
            claim["reason"] = ""
        claim["ok"] = not claim["reason"]
    return claims


PROBLEMS = {"changed_meaning": "It changes the source's meaning.", "missing_context": "It leaves out important context.",
            "not_stated": "The cited passage does not say this."}


def compare(claims: list[dict], evidence: list[dict]) -> dict:
    """Verdicts by sentence number. Small batches run side by side, since models skip sentences in long lists."""
    starts = range(0, len(claims), config.CHECK_BATCH)
    with ContextThreadPoolExecutor(max_workers=4) as pool:
        batches = pool.map(lambda start: compare_batch(claims[start:start + config.CHECK_BATCH], evidence), starts)
        return {start + n: verdict for start, batch in zip(starts, batches) for n, verdict in batch.items()}


def compare_batch(claims: list[dict], evidence: list[dict]) -> dict:
    """Verdicts by sentence number. Models sometimes skip sentences in a long list, so those are asked about once more."""
    verdicts = {v.sentence: v for v in llm.compare_with_sources(claims, evidence).verdicts if 1 <= v.sentence <= len(claims)}
    skipped = [i for i in range(1, len(claims) + 1) if i not in verdicts]
    if skipped:
        again = llm.compare_with_sources([claims[i - 1] for i in skipped], evidence).verdicts
        verdicts |= {skipped[v.sentence - 1]: v for v in again if 1 <= v.sentence <= len(skipped)}
    return verdicts


def check_review(review: str, evidence: list[dict], known: list[dict] = ()) -> tuple[list[dict], bool]:
    """Run the quick check and the comparison of meaning side by side. Also returns whether the comparison worked.

    `known` holds sentences already checked in an earlier round. Unchanged ones keep their result.
    """
    earlier = {c["text"]: c for c in known}
    claims = [earlier.get(c["text"]) or {**c, "ids": [n for n in c["ids"] if 1 <= n <= len(evidence)]}
              for c in review_sentences(review)]
    new = [c for c in claims if c["text"] not in earlier]
    cited = [c for c in new if c["ids"]]
    with ContextThreadPoolExecutor(max_workers=1) as pool:
        comparing = pool.submit(compare, cited, evidence)
        check_claims(new, evidence)
        try:
            verdicts = comparing.result()
        except Exception:
            log.exception("Comparing with the sources failed")
            return claims, False
    for i, claim in enumerate(cited, 1):
        verdict = verdicts.get(i)
        if not claim["ok"]:
            continue  # the quick check already found a problem
        if verdict is None:
            claim.update(ok=False, reason="The checker did not give a verdict on it.")
        elif verdict.verdict != "supported":
            claim.update(ok=False, reason=f"{PROBLEMS[verdict.verdict]} {squash(verdict.problem)}".strip())
    return claims, True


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
