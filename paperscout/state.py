"""The data that flows through the graph. Each node reads it and returns only the fields it changes."""

from operator import add
from typing import Annotated, TypedDict

from .sources import Paper


class State(TypedDict, total=False):
    question: str
    autopilot: bool  # skip the two approval steps
    aspects: list[str]
    queries: list[str]
    named: list[dict]  # papers the question names: {"name", "title"}
    blocked: str  # why the question was refused
    quotes_only: bool  # keep language models out of this run
    widened: bool
    papers: list[Paper]
    chunks: list[dict]  # {"heading", "text", "paper"}
    evidence: list[dict]  # the chunks the answer is written from; citation [n] is evidence[n - 1]
    review: str  # written review, empty when quoting
    themes: list[dict]  # quoted review
    unanswered: list[str]
    remarks: str
    claims: list[dict]
    compared: bool  # whether the meaning check ran, and not only the quick one
    removed: list[dict]  # sentences taken out because their sources do not support them
    notes: Annotated[list[str], add]  # messages for the reader; each node's notes are appended
