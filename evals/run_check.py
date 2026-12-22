"""Measure the source check on sentences with known answers.

    python -m evals.run_check                              # the model the app uses
    python -m evals.run_check openai/gpt-oss-20b --repeat 3
    python -m evals.run_check --sets second "second held out"

Half the sentences distort their passage and should fail. The other half are faithful and should pass.
The prompt was tuned on the "first" and "second" sets only, so the held out sets show how it does on new text.
The second sets hold two mistakes seen on the live site: a statement moved to another subject, and an invented reason.
"""

import argparse
import json
import time

from paperscout import checks, config, llm

PAUSE = 62
config.CACHE_SECONDS = 0  # repeats must ask again
DATA = json.loads((config.ROOT / "evals" / "check_cases.json").read_text("utf-8"))


def verdicts(model: str | None, sets: list[str]) -> list[dict]:
    """Check each set as one review, as the app does. None uses the quick check alone."""
    out = []
    for name in sets:
        cases = [c for c in DATA["cases"] if c["set"] == name]
        for i in range(0, len(cases), config.CHECK_BATCH):  # one call each, spaced to fit Groq's free limits
            if model and out:
                time.sleep(PAUSE)
            out += check_set(model, cases[i:i + config.CHECK_BATCH])
    return out


def check_set(model: str | None, cases: list[dict]) -> list[dict]:
    names = list(dict.fromkeys(c["passage"] for c in cases))
    evidence = [{"text": DATA["passages"][n], "heading": "Results", "paper": {"title": n, "year": "2024"}} for n in names]
    review = "\n\n".join(f"{c['sentence'][:-1]} [{names.index(c['passage']) + 1}]." for c in cases)
    if model is None:
        return checks.check_claims(checks.review_sentences(review), evidence)
    config.CHECK_MODEL, config.CHECK_BACKUP = model, ""  # measure this model alone
    claims, compared = checks.check_review(review, evidence)
    if not compared:
        raise SystemExit(f"{model} did not answer")
    return claims


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the source check")
    parser.add_argument("models", nargs="*", default=[config.CHECK_MODEL])
    parser.add_argument("--repeat", type=int, default=1)
    names = list(dict.fromkeys(c["set"] for c in DATA["cases"]))
    parser.add_argument("--sets", nargs="+", choices=names, default=names)
    args = parser.parse_args()
    cases = [c for name in args.sets for c in DATA["cases"] if c["set"] == name]
    if not llm.available():
        parser.error("Set GROQ_API_KEY in .env first.")
    for model in [None, *args.models]:
        for _ in range(args.repeat if model else 1):
            rows = list(zip(cases, verdicts(model, args.sets), strict=True))
            for name in args.sets:
                caught = [not v["ok"] for c, v in rows if c["set"] == name and not c["faithful"]]
                kept = [v["ok"] for c, v in rows if c["set"] == name and c["faithful"]]
                print(f"{model or 'quick check only'}, {name} set: caught {sum(caught)} of {len(caught)} distortions, "
                      f"kept {sum(kept)} of {len(kept)} faithful sentences")
            for c, v in rows:
                if v["ok"] != c["faithful"]:
                    print(f"   wrong: {v['text']}  {v['reason']}")


if __name__ == "__main__":
    main()
