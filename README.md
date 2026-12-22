# PaperScout

A literature research agent that runs entirely in your browser. Ask a question, and it finds papers, reads them, and answers with passages you can check.

**Live site: https://anshuiitb.github.io/paper-scout/**

## How it works

| Stage | What happens |
|---|---|
| Plan | Splits the question into parts and writes search queries. **You can edit both.** |
| Search | Queries arXiv (through Hugging Face Papers), OpenAlex and Europe PMC in parallel. Widens the search once if fewer than 3 papers match. |
| Choose papers | A cross-encoder scores each abstract against the question. **You pick what to read.** |
| Read | Loads full text from arXiv, Europe PMC or NCBI. Falls back to the abstract when there is no readable copy. |
| Find passages | BM25 narrows each paper, sentence embeddings are fused in, and the cross-encoder picks the final 12 passages. |
| Write | With a language model: a cited review. Without one: the best sentences, quoted directly. |
| Check claims | Each cited sentence is compared with the passages it cites, and any figure missing from them is flagged. |

You can download the result as Markdown and the references as BibTeX.

There is no backend. Both ranking models run in a web worker through [Transformers.js](https://github.com/huggingface/transformers.js), and the first search downloads about 46 MB of model files, plus the runtime, which the browser then caches.

## Written reviews

PaperScout works without any API key. To get a written review instead of quotes, select **Connect a language model** and paste a key from Groq, Cerebras or OpenRouter. The key is kept in that browser tab only and is sent only to the provider.

## Run it locally

Needs Node 20 or newer. There is nothing to install.

```
npm start    # http://localhost:5173
npm test
```

## Code

| File | Role |
|---|---|
| `js/pipeline.js` | The agent: stages, retry, approval steps, claim checking |
| `js/text.js` | Planning without a model, chunking, BM25, rank fusion, BibTeX |
| `js/sources.js` | Paper search and full text |
| `js/worker.js`, `js/models.js` | Embedding and re-ranking models |
| `js/llm.js` | Optional language model |
| `js/app.js` | Interface |

## Deploying

The live site is the `gh-pages` branch, served as is with no build step:

```
git push origin main:gh-pages
```

## Limits

- The claim check measures how well a passage matches a sentence. It catches invented figures and unrelated citations, but it can miss a subtle misreading.
- Paywalled papers are read from their abstracts only.
- The search services are free and shared, so one may be briefly unavailable. The others still answer.

## Credits

Inspired by [Paper-Pilot](https://github.com/Akshat-0105/Paper-Pilot), a Python and LangGraph research agent. The stages and approval steps follow its design; the code here is written from scratch for the browser.

`models/` contains quantised ONNX copies of [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2) and [ms-marco-MiniLM-L-6-v2](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2), by the Sentence Transformers project and converted by Xenova. Both original models are released under Apache 2.0.
