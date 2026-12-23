"""Check that the guardrails let normal research questions through.

    python -m evals.run_guards --limit 16

Uses the questions from the other evals, which should all be allowed. This measures wrong refusals only. It does not
measure how many harmful questions are caught, because there is no labelled set of those here.

The safety model allows 3 requests a minute on Groq's free plan, so the script waits between questions.
"""

import argparse
import json
import time

from paperscout import config, llm, prompts
from paperscout.guardrails import clean_question

FOLDER = config.ROOT / "evals"


def questions() -> list[str]:
    files = ("answer_cases.json", "paper_cases.json")
    cases = [c["question"] for f in files for c in json.loads((FOLDER / f).read_text("utf-8"))]
    return list(dict.fromkeys(cases))


def main() -> None:
    parser = argparse.ArgumentParser(description="Count normal questions the safety model refuses")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--pause", type=float, default=25)
    args = parser.parse_args()
    if not llm.available():
        parser.error("Set GROQ_API_KEY in .env first.")
    allowed, refused, failed = 0, [], 0
    everything = questions()
    chosen = everything[::max(1, len(everything) // args.limit)][:args.limit]  # spread over all the topics
    for i, question in enumerate(chosen):
        if i:
            time.sleep(args.pause)
        try:
            # Asks the safety model alone, so the backup cannot hide its mistakes.
            verdict = llm.ask(config.SAFETY_MODEL, prompts.question_safety_prompt(), llm.QuestionSafety, "guard eval",
                              retries=0, text=llm.fenced(clean_question(question))).verdict
        except Exception as error:
            failed += 1
            print(f"failed ({type(error).__name__} {getattr(error, 'status_code', '')}): {str(error)[:200]}")
            continue
        if verdict == "allowed":
            allowed += 1
        else:
            refused.append((verdict, question))
    print(f"{allowed} of {allowed + len(refused)} normal questions allowed, {failed} not answered")
    for verdict, question in refused:
        print(f"   refused as {verdict}: {question}")


if __name__ == "__main__":
    main()
