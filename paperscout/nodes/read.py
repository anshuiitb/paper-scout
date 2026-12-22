"""Step 7: open the chosen papers together and cut them into chunks."""

from langsmith.utils import ContextThreadPoolExecutor

from .. import config
from ..sources import fetch_sections
from ..state import State
from ..text import chunk_sections


def read(state: State) -> State:
    with ContextThreadPoolExecutor(max_workers=config.MAX_PAPERS) as pool:
        texts = list(pool.map(fetch_sections, state["papers"]))
    papers = [{**p, "full_text": full} for p, (_, full) in zip(state["papers"], texts)]
    chunks = [{**c, "paper": p} for p, (sections, _) in zip(papers, texts) for c in chunk_sections(sections)]
    return {"papers": papers, "chunks": chunks}
