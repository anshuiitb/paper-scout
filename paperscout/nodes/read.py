"""Step 7: open the chosen papers together and cut them into chunks."""

from langsmith.utils import ContextThreadPoolExecutor

from .. import config
from ..index import paper_chunks
from ..state import State


def read(state: State) -> State:
    with ContextThreadPoolExecutor(max_workers=config.MAX_PAPERS) as pool:
        texts = list(pool.map(paper_chunks, state["papers"]))
    papers = [{**p, "full_text": full} for p, (_, full) in zip(state["papers"], texts)]
    chunks = [{**c, "paper": p} for p, (found, _) in zip(papers, texts) for c in found]
    return {"papers": papers, "chunks": chunks}
