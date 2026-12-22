"""Text helpers: keywords, sentence splitting, chunking and keyword ranking."""

import math
import re
from collections import Counter

from . import config

STOPWORDS = set("""a about above after again against all also am an and any are as at be because been before being
below between both but by can cause causes could decide decides did do does doing down during each etc explain find
for from further give had has have having he help her here how i if in into is it its itself just latest list me more
most my no nor not of off on once only or other our out over own paper papers please recent same she should show so
some such summarize tell than that the their them then there these they this those through to too under understand
until up use used using very was we were what when where which while who whom why will with would you your compare
comparison describe discuss work works working official versus vs many much best better state main different across
effective effectively actually""".split())

FILLER = re.compile(
    r"^(?:(?:please|can|could|would|you|i|we|want|need|like|to|find|tell|me|us|show|help|understand|explain|"
    r"describe|summari[sz]e|discuss|and|also|then)\s+)+", re.I)
PRONOUN = re.compile(r"\b(?:it|its|they|them|their|this|these)\b", re.I)
ASPECT_BREAK = re.compile(
    r"[?;.](?:\s|$)|,\s+(?:and\s+)?|\s+and\s+(?=(?:how|what|why|when|where|which|who|does|do|is|are|can|compare|"
    r"explain|describe|discuss)\b)", re.I)
WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")


def squash(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def tokenize(text: str) -> list[str]:
    return WORD.findall(text.lower())


def keywords(text: str) -> list[str]:
    return [t for t in tokenize(text) if len(t) > 1 and t not in STOPWORDS]


def unique(items):
    return list(dict.fromkeys(items))


def normalize_title(title: str) -> str:
    return re.sub(r"[\W_]", "", title.lower())


# ---------- Papers named in the question ----------

QUOTED = re.compile(r"[\"\u201c]([^\"\u201c\u201d]{4,200})[\"\u201d]")
# Fields and tools, not single papers. Searching for them alone finds nothing useful.
TOO_BROAD = {"ai", "ml", "nlp", "llm", "llms", "rag", "gpu", "gpus", "api", "dna", "rna", "mrna", "mri", "usa", "uk", "eu", "crispr", "covid-19"}


def names_in(question: str) -> list[str]:
    """Paper titles in quotes, and method names such as Self-RAG or LoRA, that the question mentions."""
    titles = [squash(t) for t in QUOTED.findall(question)]
    words = [w for w in WORD.findall(QUOTED.sub(" ", question)) if sum(c.isupper() for c in w) >= 2]
    return unique(titles + [w for w in words if w.lower() not in TOO_BROAD])[:2]


def is_named(title: str, name: str) -> bool:
    """Whether a paper is called this: "Self-RAG: Learning to Retrieve" is, "Better than Self-RAG" is not."""
    return normalize_title(name) in (normalize_title(title), normalize_title(title.split(":")[0]))


# ---------- Planning without a language model ----------

def _topic(text: str) -> str:
    """What a question is about: a named method (CRISPR, Self-RAG), else its first keyword phrase."""
    words = WORD.findall(text)
    for word in words:
        if sum(c.isupper() for c in word) >= 2:
            return word
    phrase = []
    for word in words:
        if keywords(word):
            phrase.append(word)
        elif phrase:
            break
    return " ".join(phrase[:3])


def split_aspects(question: str) -> list[str]:
    """Split a research question into the separate things it asks."""
    parts = [FILLER.sub("", squash(p)) for p in ASPECT_BREAK.split(squash(question))]
    parts = [p for p in parts if keywords(p)]
    if not parts:
        return [squash(question)]
    topic = _topic(parts[0])
    aspects = [parts[0]]
    for part in parts[1:]:
        # Later parts lean on the first ("how does it compare"), so name the topic in them.
        if topic and topic.lower() not in part.lower():
            if PRONOUN.search(part):
                part = PRONOUN.sub(
                    lambda m: f"{topic}'s" if m[0].lower() in ("its", "their") else topic, part, count=1)
            elif len(keywords(part)) < 3:
                part = f"{part} ({topic})"
        aspects.append(part)
    return unique(a[0].upper() + a[1:] for a in aspects)[:5]


def simple_plan(question: str) -> dict:
    aspects = split_aspects(question)
    whole = unique(keywords(question))[:6]
    queries = [" ".join(whole)] if len(whole) > 1 else []
    queries += [" ".join(unique(keywords(a))[:5]) for a in aspects]
    # The same words in another order find the same papers.
    by_words = {}
    for query in filter(None, queries):
        by_words.setdefault(tuple(sorted(query.split())), query)
    return {"aspects": aspects, "queries": list(by_words.values())[:5] or [squash(question)]}


def broaden(queries: list[str]) -> list[str]:
    """Shorter queries, for when the first search found too little."""
    out = []
    for query in queries:
        words = query.split()
        if len(words) > 2:
            out += [" ".join(words[:2]), " ".join(words[-2:])]
        elif len(words) == 2:
            out += [w for w in words if len(w) > 4]
    return [q for q in unique(out) if q not in queries][:4]


# ---------- Sentences and chunks ----------

ABBREVIATION = re.compile(
    r"(?:\b(?:e\.g|i\.e|et al|etc|vs|cf|figs?|eqs?|sec|tab|refs?|no|dr|prof|approx|resp)|\b[A-Z])\.$", re.I)
SENTENCE_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[\"'(\[]?[A-Z0-9À-ÞΑ-Ω])")


def split_sentences(text: str) -> list[str]:
    out, current = [], ""
    for piece in SENTENCE_END.split(squash(text)):
        current = f"{current} {piece}" if current else piece
        if not ABBREVIATION.search(current):
            out.append(current)
            current = ""
    return out + [current] if current else out


def chunk_sections(sections: list[dict], size: int = config.CHUNK_SIZE) -> list[dict]:
    """Pack each section's sentences into chunks, with one sentence of overlap."""
    chunks = []
    for section in sections:
        current, fresh = [], 0
        for sentence in (s for p in section["paragraphs"] for s in split_sentences(p)):
            if fresh and len(" ".join(current)) + len(sentence) > size:
                chunks.append({"heading": section["heading"], "text": " ".join(current)})
                current = [s for s in current[-1:] if len(s) < size / 3]
                fresh = 0
            current.append(sentence[: size * 3 // 2])
            fresh += 1
        if fresh and len(" ".join(current)) > 60:
            chunks.append({"heading": section["heading"], "text": " ".join(current)})
    return chunks


# ---------- Ranking ----------

SUFFIXES = (("ies", "y"), ("sses", "ss"), ("ations", "ate"), ("ation", "ate"), ("ings", ""), ("ing", ""), ("ed", ""),
            ("ly", ""), ("es", "e"), ("s", ""))


def stem(word: str) -> str:
    """Cut a word to its root, so "retrieving" matches "retrieved"."""
    for suffix, ending in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[:-len(suffix)] + ending
            break
    return word.rstrip("e")


def search_terms(text: str) -> list[str]:
    """Stems, with "fine-tuned" also counted as "fine" and "tuned"."""
    return [stem(part) for word in tokenize(text) for part in ([word, *word.split("-")] if "-" in word else [word])]


def bm25(query: str, texts: list[str], k1: float = 1.4, b: float = 0.75) -> list[float]:
    """Keyword relevance of each text to the query."""
    docs = [search_terms(t) for t in texts]
    average = sum(map(len, docs)) / (len(docs) or 1) or 1
    counts = [Counter(d) for d in docs]
    scores = [0.0] * len(docs)
    for term in unique(search_terms(" ".join(keywords(query)))):
        n = sum(term in c for c in counts)
        idf = math.log(1 + (len(docs) - n + 0.5) / (n + 0.5))
        for i, count in enumerate(counts):
            f = count[term]
            scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(docs[i]) / average))
    return scores


def order(scores) -> list[int]:
    """Positions sorted by score, best first."""
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def fuse(score_lists: list, k: int = 60) -> list[float]:
    """Reciprocal rank fusion: combine rankings whose scores are not comparable."""
    out = [0.0] * len(score_lists[0])
    for scores in score_lists:
        for rank, i in enumerate(order(scores)):
            out[i] += 1 / (k + rank + 1)
    return out


def similarity(a: str, b: str) -> float:
    """Share of keywords two sentences have in common."""
    a, b = set(keywords(a)), set(keywords(b))
    return len(a & b) / (len(a | b) or 1)
