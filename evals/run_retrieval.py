"""Measure how often retrieval finds the one sentence that answers a question.

    python -m evals.run_retrieval

Each question is asked over five papers on the same subject, so the wrong papers are plausible too. No language model
or key is needed. "found" is the share of questions whose answer reaches the writer, and "rank" rewards putting it first.
"""

import hashlib
import json
import statistics
import time

from paperscout import config
from paperscout.nodes.retrieve import retrieve
from paperscout.sources import fetch_sections
from paperscout.text import chunk_sections, normalize_title, split_sentences

HERE = config.ROOT / "evals"
CASES = HERE / "retrieval_cases.json"
GROUPS = {
    "retrieval": ["2310.11511", "2401.15884", "2403.14403", "2404.16130", "2401.18059"],
    "hallucination": ["2311.05232", "2401.01313", "2401.11817", "2402.10612", "2403.10131"],
}


def fingerprint(sentence: str) -> str:
    return hashlib.sha256(normalize_title(sentence).encode()).hexdigest()[:16]


def sections_for(paper: str) -> list[dict]:
    """A paper's text, saved locally so every run sees the same copy."""
    path = HERE / "cache" / f"paper-{paper}.json"
    if not path.exists():
        sections, full = fetch_sections({"arxiv_id": paper, "abstract": ""})
        if not full:
            raise SystemExit(f"{paper} has no readable copy")
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(sections, ensure_ascii=False), "utf-8")
    return json.loads(path.read_text("utf-8"))


def state_for(group: str, chunker) -> dict:
    papers = [{"id": p, "title": p, "year": ""} for p in GROUPS[group]]
    return {"papers": papers, "aspects": [], "chunks": [{**c, "paper": p} for p in papers for c in chunker(sections_for(p["id"]))]}


def measure(name: str, chunker, search=retrieve) -> None:
    cases = json.loads(CASES.read_text("utf-8"))
    states = {g: state_for(g, chunker) for g in GROUPS}
    ranks, sizes, start = [], [], time.perf_counter()
    for case in cases:
        evidence = search({**states[case["group"]], "question": case["question"]})["evidence"]
        hits = [i for i, e in enumerate(evidence, 1) if case["answer"] in {fingerprint(s) for s in split_sentences(e["text"])}]
        ranks.append(1 / hits[0] if hits else 0)
        sizes.append(sum(len(e["text"]) for e in evidence))
    seconds = (time.perf_counter() - start) / len(cases)
    print(f"{name:34} found {sum(r > 0 for r in ranks):>2} of {len(cases)}   rank {statistics.mean(ranks):.2f}   "
          f"{statistics.mean(sizes):>5.0f} characters   {seconds:.2f} s each", flush=True)


def main() -> None:
    measure("current settings", chunk_sections)


if __name__ == "__main__":
    main()
