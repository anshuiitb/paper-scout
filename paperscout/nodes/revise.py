"""Step 12: fix the sentences that failed the check, then remove any that still fail."""

import logging

from .. import llm
from ..checks import check_review, keep_passed, quote_review
from ..guardrails import clean_review
from ..state import State

log = logging.getLogger(__name__)


def revise(state: State) -> State:
    review, claims = state["review"], state["claims"]
    failed = [c for c in claims if not c["ok"]]
    try:
        new_review = clean_review(llm.revise_review(review, failed, state["evidence"]).review)
        new_claims, compared = check_review(new_review, state["evidence"])
        passed = sum(c["ok"] for c in new_claims)
        # An uncompared rewrite could pass only because the stricter check did not run.
        if compared and len(new_claims) - passed < len(failed) and passed >= sum(c["ok"] for c in claims) * 0.8:
            review, claims = new_review, new_claims
    except Exception:
        log.exception("Revising failed")

    removed = [c for c in claims if not c["ok"]]
    update = {"review": keep_passed(review, claims), "claims": [c for c in claims if c["ok"]], "removed": removed}
    if not update["claims"]:  # nothing survived, so quote the papers instead
        themes, unanswered = quote_review(state["aspects"], state["evidence"])
        update |= {"review": "", "themes": themes, "unanswered": unanswered, "remarks": "",
                   "notes": ["No written sentence passed the source check, so key passages are quoted instead."]}
    return update
