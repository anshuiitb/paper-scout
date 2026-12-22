"""The searchable form of each paper: small chunks, and a vector for each. Both are cached, so a paper is prepared once."""

import logging

import numpy as np
from langsmith.utils import ContextThreadPoolExecutor

from . import config
from .cache import Cache
from .models import embed
from .sources import fetch_sections
from .text import chunk_sections

log = logging.getLogger(__name__)

papers = Cache(80)
vectors = Cache(6000)  # about 9 MB
_ahead = ContextThreadPoolExecutor(max_workers=2)


def paper_chunks(paper: dict) -> tuple[list[dict], bool]:
    """A paper's chunks, and whether they come from the full text."""
    def make():
        sections, full = fetch_sections(paper)
        return chunk_sections(sections), full
    # A paper that could not be opened may work next time, so only full texts are kept.
    return papers.get(paper["id"], make, keep=lambda value: value[1])


def fetch_ahead(chosen: list[dict]) -> None:
    """Start opening and indexing likely papers while the reader is still choosing."""
    def quietly(paper):
        try:
            chunks, _ = paper_chunks(paper)
            if config.CHUNKS_PER_PAPER >= len(chunks):  # every chunk will need a vector
                embed_cached([search_text(c) for c in chunks])
        except Exception:
            log.exception("Could not prepare a paper ahead of time")
    for paper in chosen:
        _ahead.submit(quietly, paper)


def search_text(chunk: dict) -> str:
    """A chunk with its section heading, which often names the subject the text leaves out."""
    return f"{chunk['heading']}. {chunk['text']}"


def embed_cached(texts: list[str]) -> np.ndarray:
    """embed(), but only for texts that have no vector yet."""
    made = {}
    new = [t for t in dict.fromkeys(texts) if not vectors.has(t)]
    if new:
        made = dict(zip(new, embed(new)))
    return np.array([vectors.get(t, lambda t=t: made[t] if t in made else embed([t])[0]) for t in texts])
