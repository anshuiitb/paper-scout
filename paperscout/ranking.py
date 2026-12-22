"""Scoring shared by the steps that rank papers and passages."""

from .models import rerank
from .state import State


def targets_for(state: State) -> list[str]:
    """Score text against the question and each aspect, so a paper that answers one part well is not buried."""
    return list(dict.fromkeys([state["question"], *state["aspects"]]))[:4]


def best_scores(targets: list[str], texts: list[str]) -> list[float]:
    flat = rerank([(q, t) for q in targets for t in texts])
    return [max(flat[i::len(texts)]) for i in range(len(texts))]
