"""Step 11: fix the sentences that failed the check, then remove any that still fail."""

import logging

from .. import llm
from ..checks import check_review, quote_review, replace_sentences
from ..guardrails import clean_review
from ..state import State
from ..text import squash

log = logging.getLogger(__name__)


def revise(state: State) -> State:
    claims = state["claims"]
    review, fixed = fix(state["review"], claims, state["evidence"], state.get("compared", False))
    removed = [c for c in fixed if not c["ok"]]
    update = {"review": replace_sentences(review, [c["text"] if c["ok"] else "" for c in fixed]),
              "claims": [c for c in fixed if c["ok"]], "removed": removed}
    if not update["claims"]:  # nothing survived, so quote the papers instead
        themes, unanswered = quote_review(state["aspects"], state["evidence"])
        update |= {"review": "", "themes": themes, "unanswered": unanswered, "remarks": "",
                   "notes": ["No written sentence passed the source check, so key passages are quoted instead."]}
    return update


def fix(review: str, claims: list[dict], evidence: list[dict], compared: bool) -> tuple[str, list[dict]]:
    """Have the failed sentences rewritten and check them again. Returns the old review if that does not work."""
    failed = [c for c in claims if not c["ok"]]
    try:
        rewrites = {r.number: squash(clean_review(r.sentence)) for r in llm.revise_sentences(failed, evidence).rewrites}
        numbers = {id(c): i for i, c in enumerate(failed, 1)}
        # A sentence the model left out of its answer keeps its old text, so it fails again and is removed.
        new_review = replace_sentences(review, [rewrites.get(numbers[id(c)], c["text"]) if not c["ok"] else c["text"]
                                                for c in claims])
        new_claims, checked = check_review(new_review, evidence, claims if compared else ())
        # A rewrite that was not compared could pass only because the stricter check did not run.
        if checked and sum(c["ok"] for c in new_claims) >= sum(c["ok"] for c in claims):
            return new_review, new_claims
    except Exception:
        log.exception("Revising failed")
    return review, claims
