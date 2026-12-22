"""Step 10: fix or remove the sentences that failed the check. Runs at most once."""

import logging

from .. import llm
from ..checks import check_claims
from ..state import State

log = logging.getLogger(__name__)


def revise(state: State) -> State:
    """One attempt to fix sentences that failed the check. Kept only if fewer sentences fail afterwards."""
    failed = [c for c in state["claims"] if not c["ok"]]
    try:
        review = llm.revise_review(state["review"], failed, state["evidence"]).review
        claims = check_claims(review, state["evidence"])
        kept = sum(c["ok"] for c in claims)
        if sum(not c["ok"] for c in claims) < len(failed) and kept >= sum(c["ok"] for c in state["claims"]) * 0.8:
            return {"review": review, "claims": claims, "revised": True}
    except Exception:
        log.exception("Revising failed")
    return {"revised": True}
