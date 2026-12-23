"""Measure whether the right papers are found, on questions with known papers.

    python -m evals.run_papers            # carry on where the last run stopped
    python -m evals.run_papers --fresh    # start again
    python -m evals.run_papers --limit 5  # do five more questions, then stop

Each question lists the arXiv ids of the papers that should be found. The sets are:
    tuned       names a method, and was used while building the search for named papers
    named       names a method, and was not
    described   describes the paper's idea without naming it
    new         the same, but written after the search for described papers was built

Hugging Face allows 50 searches in five minutes, so the script waits between questions once that is nearly used.
"""

import argparse
import json
import time

from paperscout import config, llm
from paperscout.nodes import rank as ranking
from paperscout.nodes.plan import plan
from paperscout.nodes.review_papers import preselect
from paperscout.sources import search_papers

CASES = json.loads((config.ROOT / "evals" / "paper_cases.json").read_text("utf-8"))
OUT = config.ROOT / "evals" / "results" / "papers.json"
WINDOW, ALLOWED = 300, 45
ranking.fetch_ahead = lambda papers: None  # only titles and abstracts are needed here


def positions(state: dict, queries: list[str], named: list[dict]) -> dict:
    """Which papers these searches found, and which would be ticked for reading."""
    papers, failed = search_papers(queries)
    if "arXiv" in failed:
        raise SystemExit("arXiv search is over its limit. Run this again in five minutes to carry on.")
    ranked = ranking.rank({**state, "named": named, "papers": papers})["papers"]
    ticked = set(preselect(ranked))
    return {"found": [p["arxiv_id"] for p in papers if p.get("arxiv_id")],
            "read": [p["arxiv_id"] for p in ranked if p["id"] in ticked and p.get("arxiv_id")]}


def run(case: dict) -> dict:
    state = {"question": case["question"]}
    state |= plan(state)
    if state.get("notes"):
        raise SystemExit("The planning models are over their daily limit. Run this again later to carry on.")
    # Leaving out the searches for names shows what they add. The rest are cached, so this costs no requests.
    own = {n["title"] or n["name"] for n in state["named"]}
    return {"queries": state["queries"], "named": state["named"], "full": positions(state, state["queries"], state["named"]),
            "without names": positions(state, [q for q in state["queries"] if q not in own] or [case["question"]], [])}


def report(done: dict) -> None:
    print(f"\n{'':12}{'papers':>8}{'found':>8}{'read':>8}{'read without name searches':>30}")
    for name in ("tuned", "named", "described", "new"):
        rows = [(c, done[c["question"]]) for c in CASES if c["set"] == name and c["question"] in done]
        total = sum(len(c["papers"]) for c, _ in rows)
        count = lambda run, step: sum(p in r[run][step] for c, r in rows for p in c["papers"])
        print(f"{name:12}{total:>8}{count('full', 'found'):>8}{count('full', 'read'):>8}{count('without names', 'read'):>30}")
    for c in CASES:
        if r := done.get(c["question"]):
            for p in c["papers"]:
                if p not in r["full"]["read"]:
                    print(f"   {'not ticked' if p in r['full']['found'] else 'not found'}: {p}  {c['question']}")
    print(f"{len(done)} of {len(CASES)} questions done")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure whether the right papers are found")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--limit", type=int, default=len(CASES))
    args = parser.parse_args()
    if not llm.available():
        parser.error("Set GROQ_API_KEY in .env first.")
    done = json.loads(OUT.read_text("utf-8")) if OUT.exists() and not args.fresh else {}
    todo = [c for c in CASES if c["question"] not in done][:args.limit]
    start, used = time.monotonic(), 0
    try:
        for case in todo:
            if used + config.MAX_SEARCHES > ALLOWED:
                time.sleep(max(0, WINDOW - (time.monotonic() - start)))
                start, used = time.monotonic(), 0
            done[case["question"]] = result = run(case)
            used += len(result["queries"])
            OUT.parent.mkdir(exist_ok=True)
            OUT.write_text(json.dumps(done, ensure_ascii=False, indent=1), "utf-8")
    finally:
        report(done)


if __name__ == "__main__":
    main()
