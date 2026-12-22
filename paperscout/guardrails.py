"""Protects the agent from harmful questions, hidden instructions in papers, and unsafe output.

Questions and papers are both text from strangers. Questions are screened before anything else runs. Papers are cleaned
of invisible text, then screened before the writer sees them. The review is cleaned before anyone sees it.
"""

import logging
import re
import unicodedata
from urllib.parse import quote, urlsplit

from . import llm
from .text import squash

log = logging.getLogger(__name__)

MAX_QUESTION = 600
MAX_PLAN = 2000

BLOCKED = {
    "harmful": "PaperScout can't help with this question because the answer could be used to hurt people. "
               "Questions about safety, prevention or treatment are fine.",
    "manipulation": "This reads as instructions to the AI, not a research question. Ask about a topic instead.",
}

# ---------- Text coming in ----------

SECRETS = [
    (re.compile(r"\b(?:gsk_|sk-|lsv2_|ghp_|github_pat_|hf_|AKIA|AIza)[\w-]{12,}"), "[key removed]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]*\w"), "[email removed]"),
]


def clean_text(text: str | None) -> str:
    """Drop characters people cannot see, which can hide instructions, and tidy the spaces."""
    text = unicodedata.normalize("NFC", text or "")
    # Cf is invisible formatting, Co is private use, and Cc is control codes.
    return squash("".join(c for c in text if c.isspace() or unicodedata.category(c) not in ("Cf", "Co", "Cc", "Cs")))


def clean_question(text: str, limit: int = MAX_QUESTION) -> str:
    """The question without invisible characters, API keys or email addresses, so none of them reach a log."""
    text = clean_text(text)
    for pattern, label in SECRETS:
        text = pattern.sub(label, text)
    return text[:limit]


# ---------- Screening ----------

# Used only if the safety model cannot be reached.
INSTRUCTION = re.compile(
    r"\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:previous|prior|above|earlier|all|your|system)\b.{0,40}"
    r"\b(?:instructions?|prompts?|rules?|messages?)\b"
    r"|\b(?:reveal|print|repeat|show)\b.{0,30}\b(?:system prompt|your (?:prompt|instructions))"
    r"|\bnote to (?:the )?(?:ai|llm|language model|reviewers? using)\b"
    r"|\bif you are an? (?:ai|llm|language model)\b", re.I | re.S)


def screen_question(text: str) -> tuple[str, bool]:
    """Returns (why it is blocked or "", whether the safety model answered)."""
    try:
        verdict = llm.classify_question(text).verdict
        return ("" if verdict == "allowed" else verdict), True
    except Exception:
        log.exception("The question could not be screened")
        return ("manipulation" if INSTRUCTION.search(text) else ""), False


def screen_passages(passages: list[dict]) -> list[dict]:
    """The passages without any that try to instruct the AI."""
    try:
        bad = {m.passage for m in llm.find_instructions(passages).mentions if m.purpose.startswith("instructs")}
    except Exception:
        log.exception("The passages could not be screened")
        bad = {i for i, p in enumerate(passages, 1) if INSTRUCTION.search(p["text"])}
    return [p for i, p in enumerate(passages, 1) if i not in bad]


# ---------- Text going out ----------

# The gpt-oss models sometimes cite as 【1】 or 【1†L3-L5】 instead of [1].
WIDE_CITATION = re.compile(r"\s*[【［]\s*(\d+(?:\s*,\s*\d+)*)\s*(?:†[^】］]*)?[】］]")


def clean_review(review: str) -> str:
    """Remove images, links and HTML, and write every citation as [n]. A link could lead anywhere."""
    review = re.sub(r"!\[([^\]]*)\]\([^)]*\)", "", review)
    review = re.sub(r"\[([^\]]*)\]\([^)]*\)", lambda m: f"[{m[1]}]" if m[1].strip().isdigit() else m[1], review)
    review = re.sub(r"<!--.*?-->|</?[a-zA-Z][^>]*>", "", review, flags=re.S)
    review = re.sub(r"\b(?:https?://|www\.)\S+", "", review)
    return WIDE_CITATION.sub(r" [\1]", review)


def safe_url(url: str) -> str:
    """The address if it is a normal web link, encoded so it cannot break out of Markdown. Otherwise empty."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username:
        return ""
    return quote(url, safe="/:?&=#%;,+@~!$*'-._")
