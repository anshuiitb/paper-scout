# PaperScout

A literature research agent built with LangGraph. Ask a question, and it finds papers, reads them, and answers with passages you can check.

**Live site:** https://paper-scout.onrender.com

It runs on Render's free plan, which sleeps when nobody is using it. The first visit can take a minute to load, and a full review takes about two minutes.

## The graph

```mermaid
graph TD
    START([Start]) --> guard
    guard -. allowed .-> plan
    guard -. refused .-> END
    plan --> review_plan
    review_plan -.-> search
    review_plan -. edit refused .-> END
    search -. fewer than 3 papers .-> widen
    widen --> search
    search -. nothing found .-> END
    search -.-> rank
    rank --> review_papers
    review_papers --> read
    read --> retrieve
    retrieve --> screen
    screen --> write
    write -. written review .-> check
    write -. direct quotes .-> END
    check -. all supported .-> END
    check -. some fail .-> revise
    revise --> END([End])

    classDef human fill:#ffe27a,stroke:#16507f,color:#14222f
    class review_plan,review_papers human
```

The two yellow nodes pause the graph with `interrupt()` until you answer.

| Node | What it does |
|---|---|
| `plan` | Splits the question into parts and writes search queries |
| `review_plan` | **You edit the plan** |
| `search` | Queries arXiv, OpenAlex and Europe PMC in parallel |
| `widen` | Adds shorter queries, once, if fewer than 3 papers match |
| `rank` | Scores each abstract against the question with a cross-encoder |
| `review_papers` | **You choose what to read** |
| `read` | Loads full text from arXiv, Europe PMC or NCBI, or the abstract if there is no readable copy |
| `retrieve` | Finds the best passages with keywords (BM25), then embeddings, then the cross-encoder |
| `write` | Writes a cited review with Groq, or quotes the best sentences if no key is set |
| `check` | Compares every sentence with the passages it cites, and flags figures they do not contain |
| `revise` | Rewrites or removes the sentences that failed, once |

## Run it

Needs Python 3.12 or newer. On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env
streamlit run app.py
```

Then add your keys to `.env`. Both are optional:

| Key | Without it |
|---|---|
| `GROQ_API_KEY` | Answers are direct quotes instead of a written review |
| `LANGSMITH_API_KEY` | Runs are not traced |

Run the tests with `pytest`. They need no keys or network.

## Tracing

With a LangSmith key, every run appears in the `paper-scout` project, with the time taken by each node, search, model call and ranking step. Traces include the questions people ask.

## Comparing prompts

Each prompt in [`paperscout/prompts.py`](paperscout/prompts.py) has named variants. This runs them all on the same questions and the same evidence, and prints a score table:

```powershell
python -m evals.run_ab write
python -m evals.run_ab plan
```

It measures how many sentences their sources support, how many are cited, grades from a separate judge model, and speed. With a LangSmith key, each variant is also saved as an experiment. Set the winner in `ACTIVE` in `prompts.py`.

## Code

Each file does one job. To follow the agent, read `graph.py`, then `state.py`, then `nodes/` in graph order.

```
app.py                  Web page (Streamlit)
paperscout/
  graph.py              Connects the steps and decides which comes next
  state.py              The data shared between steps
  nodes/                One file per step of the graph
    plan.py             Split the question and write searches
    review_plan.py      Pause for you to edit the plan
    search.py           Find papers
    widen.py            Search again if too few were found
    rank.py             Put the best papers first
    review_papers.py    Pause for you to choose papers
    read.py             Load the full text
    retrieve.py         Find the passages that matter
    write.py            Write the review
    check.py            Check it against the sources
    revise.py           Fix what failed
  prompts.py            Every prompt and its variants
  llm.py                Calls to Groq
  sources.py            arXiv, OpenAlex, Europe PMC and NCBI
  models.py             The two ranking models
  ranking.py            Scoring shared by rank and retrieve
  checks.py             Claim checking and quoted answers
  text.py               Chunking, keyword ranking and the planner used without a key
  report.py             BibTeX and Markdown downloads
  config.py             Settings from .env
evals/run_ab.py         Prompt comparison
tests/                  One test file per area
```

## Deploy on Render

1. In Render, choose **New**, then **Blueprint**, and pick this repository. It reads `render.yaml`.
2. Enter your keys when asked.

The free plan is slow and goes to sleep when idle, so the first visit takes longer. `MAX_RUNS_PER_HOUR` (20 by default) limits how fast visitors can use up your Groq quota.

## Limits

- The claim check measures how well a passage matches a sentence. It catches invented figures and unrelated citations, but it can miss a subtle misreading.
- Paywalled papers are read from their abstracts only.
- The search services are free and shared, so one may be briefly unavailable. The others still answer.

## Models

`models/` holds quantised ONNX copies of [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2) and [ms-marco-MiniLM-L-6-v2](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2), by the Sentence Transformers project and converted by Xenova. The original models are released under Apache 2.0.
