"""Step 9: compare every sentence of the review with the passages it cites."""

from ..checks import check_claims
from ..state import State


def check(state: State) -> State:
    return {"claims": check_claims(state["review"], state["evidence"])}
