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
    retrieve --> write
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
| `guard` | Refuses harmful questions and attempts to take over the AI |
| `plan` | Splits the question into parts and writes search queries. Papers the question names, such as Self-RAG, also get searches of their own |
| `review_plan` | **You edit the plan**. Edits are screened like the question |
| `search` | Queries arXiv and Europe PMC in parallel, without waiting long for a slow one |
| `widen` | Adds shorter queries, once, if fewer than 3 papers match |
| `rank` | Scores each abstract against the question with a cross-encoder, puts papers the question names first, and starts opening the best papers |
| `review_papers` | **You choose what to read** |
| `read` | Loads full text from arXiv, Europe PMC or NCBI, or the abstract if there is no readable copy |
| `retrieve` | Finds the best passages with keywords (BM25), then embeddings, then the cross-encoder |
| `write` | Screens the passages for hidden instructions while writing a cited review with Groq, or quotes the best sentences if no key is set |
| `check` | Checks every sentence against the passages it cites, in the two ways described below |
| `revise` | Rewrites the sentences that failed, checks them again, and removes any that still fail |

## How sentences are checked

Two checks run side by side:

1. **Rules and a ranking model** catch missing citations, figures that are not in the source, limits turned around ("up to 3" for "no less than 3"), and passages on another subject.
2. **A second language model** compares meaning. It looks for reversed findings, possibilities stated as facts, missing conditions, such as a result measured only after a treatment, statements moved to another subject, and reasons the source does not give.

`python -m evals.run_check` measures this on 46 labelled sentences, half of them distorted. The rules alone caught 2 of 23 distortions. With Qwen as the second model, one run caught 22 of 23 and kept 22 of 23 faithful sentences. The prompt was tuned on 28 of the sentences. On the other 18, it caught all 9 distortions and kept all 9 faithful ones.

## How named papers are found

A search for "Self-RAG retrieval policy" can miss the Self-RAG paper, and "ResNet" is not in the title of the paper that introduced it. So for up to five names in a question:

1. The planning model gives the original title if it knows it, such as "Deep Residual Learning for Image Recognition" for ResNet.
2. That title, or the name if there is no title, gets its own search. A title the model made up matches nothing, so it is ignored.
3. Without a title, a paper counts if it is called that name or its abstract introduces it ("we propose ... (CRAG)"). Several papers can share a name, so the one closest to the question wins.

A question can also describe a paper without naming it, such as "How can a small network learn from a larger one?". The planning model then suggests up to three papers it knows. One counts only if a paper with exactly that title is found, and all but the first must also be close to the question.

`python -m evals.run_papers` measures this on 28 questions with 33 known papers, and counts how many are ticked for reading. "Without" leaves out the searches for names and suggested papers:

| Questions | Papers | Without | With |
| --- | --- | --- | --- |
| Name a method, used while building this | 11 | 3 | 10 |
| Name a method, not used | 6 | 4 | 6 |
| Describe an idea, used while building this | 8 | 2 | 6 |
| Describe an idea, written afterwards | 8 | 4 | 5 |

One run, with the described questions ranked again after a later fix. They are still the weak spot: if the planning model does not think of the paper, nothing else finds it.

## How passages are found

- **Indexing:** each paper is cut into chunks of about 600 characters, searched together with their section heading. Each chunk gets a vector.
- **Hybrid search:** BM25 on word stems and embeddings each rank the chunks. Reciprocal rank fusion combines them, and a cross-encoder makes the final choice. One paper can fill at most half the places if others have relevant passages.
- **Caching:** searches, papers, vectors and model answers are kept in memory for six hours. If two people need the same thing at once, it is fetched once.

`python -m evals.run_retrieval` asks 50 questions that each have one known answer sentence, and counts how often that sentence reaches the writer:

| Version | Found, full settings | Found, Render settings | Text sent to the writer, full settings |
|---|---|---|---|
| 900-character chunks, no headings or stems | 44 of 50 | 42 of 50 | 7,200 characters |
| Current | 46 of 50 | 47 of 50 | 4,900 characters |

The settings were chosen on these same questions, so expect a smaller gain on new ones.

## Security

`python -m evals.run_guards` checks that normal research questions are not refused. The safety model allowed all 20 it was given. How many harmful questions it catches has not been measured.

- **Questions** are screened by a safety model. API keys and email addresses are removed before anything is sent or logged.
- **Papers** are untrusted text. Hidden text and invisible characters are removed, and passages that give instructions to an AI are left out.
- **Output** loses links, images and HTML, so a planted link cannot reach a reader.
- **Network** requests go only to a fixed list of sites, including after redirects, and large pages are refused.
- **Limits** apply per visitor and overall. Visitors are counted by a salted hash of their address that is never written to disk.

If the question screen is unavailable, the answer is direct quotes only.

## Run it

Needs Python 3.12 or newer. On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env
streamlit run app.py
```

Then add your keys to `.env`. All are optional:

| Key | Without it |
|---|---|
| `GROQ_API_KEY` | Answers are direct quotes instead of a written review |
| `GEMINI_API_KEY` | There is no backup when Groq is over its limits |
| `LANGSMITH_API_KEY` | Runs are not traced |

Run the tests with `pytest`. They need no keys or network.

## How good whole answers are

`python -m evals.run_answers` runs whole questions and has a separate model mark each answer against a short list of key points. From one run of 11 questions, 10 of which papers can answer:

| Measure | Result |
| --- | --- |
| Key points covered, averaged over 10 questions | 67% |
| Key points contradicted | 0 |
| Written sentences that survived the source check | 94% |
| Time for each question | 26 seconds |
| Tokens for each question | 15,700 |

The marking model has not been compared with a person yet, and it makes mistakes, so treat the first two rows as rough. `--sheet` writes a sheet for marking the same answers by hand, and `--report` then shows how often the two agree.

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
    guard.py            Refuse harmful questions
    plan.py             Split the question and write searches
    review_plan.py      Pause for you to edit the plan
    search.py           Find papers
    widen.py            Search again if too few were found
    rank.py             Put the best papers first
    review_papers.py    Pause for you to choose papers
    read.py             Load the full text
    retrieve.py         Find the passages that matter
    write.py            Screen the passages and write the review
    check.py            Check it against the sources
    revise.py           Fix or remove what failed
  prompts.py            Every prompt and its variants
  llm.py                Calls to Groq
  sources.py            arXiv, Europe PMC and NCBI
  index.py              Chunks and vectors for each paper
  cache.py              Shared in-memory cache
  guardrails.py         Screening and cleaning of untrusted text
  limits.py             Limits per visitor and overall
  models.py             The two ranking models
  ranking.py            Scoring shared by rank and retrieve
  checks.py             Claim checking and quoted answers
  names.py              Papers the question names, even when their titles differ
  text.py               Chunking, keyword ranking and the planner used without a key
  report.py             BibTeX and Markdown downloads
  config.py             Settings from .env
evals/
  run_ab.py             Compare prompts
  run_answers.py        Score whole answers against key points
  run_check.py          Measure the source check
  run_papers.py         Measure whether the right papers are found
  run_retrieval.py      Measure passage retrieval
tests/                  One test file per area
```

## Deploy on Render

1. In Render, choose **New**, then **Blueprint**, and pick this repository. It reads `render.yaml`.
2. Enter your keys when asked.

The free plan is slow and goes to sleep when idle, so the first visit takes longer. `MAX_RUNS_PER_HOUR` (20) and `MAX_RUNS_PER_VISITOR` (6) limit how fast visitors can use up your Groq quota.

## Limits

- The source check is automatic and can still miss a mistake, or remove a sentence that was right. Read the source before relying on a claim.
- Guardrails lower the risk from hostile questions and papers, but no screen catches everything.
- Paywalled papers are read from their abstracts only.
- The search services are free and shared, so one may be briefly unavailable. The other still answers.

## Models

`models/` holds quantised ONNX copies of [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2) and [ms-marco-MiniLM-L-6-v2](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2), by the Sentence Transformers project and converted by Xenova. The original models are released under Apache 2.0.
