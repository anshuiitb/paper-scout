"""Step 10: compare every sentence of the review with the passages it cites."""

from ..checks import check_review
from ..state import State


def check(state: State) -> State:
    claims, compared = check_review(state["review"], state["evidence"])
    notes = [] if compared else ["The meaning check is unavailable, so sentences were only checked for matching topics and figures."]
    return {"claims": claims, "compared": compared, "notes": notes}
