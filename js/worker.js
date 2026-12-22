// Runs both neural models off the main thread so the page stays responsive.
import {
  AutoModelForSequenceClassification, AutoTokenizer, env, pipeline,
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

// The models ship with the site, so a visitor needs no third-party model host.
env.allowRemoteModels = false;
env.allowLocalModels = true;
// A path, not a full URL: the library's file check ignores local models given as URLs.
env.localModelPath = new URL('../models/', import.meta.url).pathname;

const EMBEDDER = 'Xenova/all-MiniLM-L6-v2';
const RERANKER = 'Xenova/ms-marco-MiniLM-L-6-v2';
const BATCH = 8;
let ready;

function load() {
  const files = new Map();
  const progress_callback = (p) => {
    if (p.status !== 'progress' || !p.file.endsWith('.onnx')) return;
    files.set(p.name, p);
    const sum = (k) => [...files.values()].reduce((n, f) => n + (f[k] || 0), 0);
    postMessage({ loading: { loaded: sum('loaded'), total: sum('total') } });
  };
  const opts = { dtype: 'q8', device: 'wasm', progress_callback };
  return Promise.all([
    pipeline('feature-extraction', EMBEDDER, opts),
    AutoTokenizer.from_pretrained(RERANKER),
    AutoModelForSequenceClassification.from_pretrained(RERANKER, opts),
  ]);
}

// Batching texts of similar length avoids spending time on padding.
async function batched(items, length, id, run) {
  const idx = items.map((_, i) => i).sort((a, b) => length(items[a]) - length(items[b]));
  const out = new Array(items.length);
  for (let i = 0; i < idx.length; i += BATCH) {
    const part = idx.slice(i, i + BATCH);
    (await run(part.map((j) => items[j]))).forEach((v, k) => { out[part[k]] = v; });
    postMessage({ id, done: Math.min(i + BATCH, idx.length), of: idx.length });
  }
  return out;
}

const tasks = {
  load: async () => true,
  embed: ([embedder], { texts }, id) => batched(texts, (t) => t.length, id, async (part) => {
    const t = await embedder(part, { pooling: 'mean', normalize: true });
    return part.map((_, i) => t.data.slice(i * t.dims[1], (i + 1) * t.dims[1]));
  }),
  rerank: ([, tokenizer, model], { pairs }, id) => batched(pairs, (p) => p[0].length + p[1].length, id, async (part) => {
    const inputs = tokenizer(part.map((p) => p[0]), {
      text_pair: part.map((p) => p[1]), padding: true, truncation: true, max_length: 384,
    });
    return Array.from((await model(inputs)).logits.data);
  }),
};

onmessage = async ({ data: { id, task, args } }) => {
  try {
    ready ??= load();
    postMessage({ id, result: await tasks[task](await ready, args, id) });
  } catch (e) {
    ready = task === 'load' ? undefined : ready;
    postMessage({ id, error: e?.message || String(e) });
  }
};
