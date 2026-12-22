// Pure text utilities. No DOM and no network, so everything here runs under `node --test`.

const STOP = new Set(`a about above after again against all also am an and any are as at be because been cause causes before being
below between both but by can could decide decides did do does doing down during each etc explain find for from further give had has
have having he help her here how i if in into is it its itself just latest list me more most my no nor not of off on
once only or other our out over own paper papers please recent same she should show so some such summarize tell than
that the their them then there these they this those through to too under understand until up use used using very was
we were what when where which while who whom why will with would you your compare comparison describe discuss work
works working official versus vs many much best better state main different across effective effectively actually`
  .split(/\s+/));

export const tokenize = (s) => (s || '').toLowerCase().match(/[\p{L}\p{N}]+(?:-[\p{L}\p{N}]+)*/gu) || [];
export const keywords = (s) => tokenize(s).filter((t) => t.length > 1 && !STOP.has(t));
export const normalizeTitle = (s) => (s || '').toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
export const squash = (s) => (s || '').replace(/\s+/g, ' ').trim();

const TEX = {
  sim: '~', approx: '≈', times: '×', pm: '±', leq: '≤', le: '≤', geq: '≥', ge: '≥', neq: '≠', to: '→', rightarrow: '→', cdot: '·',
  in: '∈', infty: '∞', ldots: '…', dots: '…', alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', lambda: 'λ', mu: 'μ',
  pi: 'π', sigma: 'σ', tau: 'τ', theta: 'θ', phi: 'φ', omega: 'ω', Delta: 'Δ', quad: ' ', log: 'log', max: 'max', min: 'min', sum: '∑',
};
/** Readable text for simple inline LaTeX. */
export const plainTex = (s) => s
  .replace(/\\(?:mathrm|mathbf|mathit|mathcal|mathbb|text|textbf|textit|textsc|operatorname|bm|boldsymbol)\s*\{([^{}]*)\}/g, '$1')
  .replace(/\\([A-Za-z]+)/g, (_, w) => TEX[w] ?? '')
  .replace(/\\([%&$#_{}])/g, '$1').replace(/\\[,;:! ]/g, ' ')
  .replace(/[{}]/g, '').replace(/\s+/g, ' ').trim();

const uniq = (xs) => [...new Set(xs)];

const FILLER = /^(?:(?:please|can|could|would|you|i|we|want|need|like|to|find|tell|me|us|show|help|understand|explain|describe|summari[sz]e|discuss|and|also|then)\s+)+/i;

const PRONOUN = /\b(?:it|its|they|them|their|this|these)\b/i;

/** What a question is about: its named method (CRISPR, Self-RAG) if there is one, else its first keyword phrase. */
function topicOf(text) {
  const words = text.match(/[\p{L}\p{N}]+(?:-[\p{L}\p{N}]+)*/gu) || [];
  const named = words.find((w) => /\p{Lu}.*\p{Lu}/u.test(w));
  if (named) return named;
  const from = words.findIndex((w) => keywords(w).length);
  const run = from < 0 ? [] : words.slice(from, from + 3);
  const stop = run.findIndex((w) => !keywords(w).length);
  return run.slice(0, stop < 0 ? 3 : stop).join(' ');
}

/** Split a research question into the separate things it asks. */
export function splitAspects(question) {
  const parts = squash(question)
    .split(/[?;.](?:\s|$)|,\s+(?:and\s+)?|\s+and\s+(?=(?:how|what|why|when|where|which|who|does|do|is|are|can|compare|explain|describe|discuss)\b)/i)
    .map((p) => squash(p).replace(FILLER, ''))
    .filter((p) => keywords(p).length > 0);
  // Later parts often lean on the first ("how does it compare"), so name the topic in them.
  const topic = topicOf(parts[0] || question);
  const aspects = parts.map((p, i) => {
    if (i === 0 || !topic || p.toLowerCase().includes(topic.toLowerCase())) return p;
    if (PRONOUN.test(p)) return p.replace(PRONOUN, (w) => (/^(?:its|their)$/i.test(w) ? `${topic}'s` : topic));
    return keywords(p).length < 3 ? `${p} (${topic})` : p;
  });
  const out = uniq(aspects.map((a) => a[0].toUpperCase() + a.slice(1))).slice(0, 5);
  return out.length ? out : [squash(question)];
}

/** Research plan used when no language model is connected. */
export function heuristicPlan(question) {
  const aspects = splitAspects(question);
  const all = uniq(keywords(question));
  const queries = aspects.map((a) => uniq(keywords(a)).slice(0, 5).join(' '));
  if (all.length > 1) queries.unshift(all.slice(0, 6).join(' '));
  // Two queries with the same words in a different order return the same papers.
  const byWords = new Map(queries.filter(Boolean).reverse().map((q) => [q.split(' ').sort().join(' '), q]));
  return { aspects, queries: [...byWords.values()].reverse().slice(0, 5) };
}

/** Looser queries for when the first search found too little. */
export function broadenQueries(queries) {
  const out = [];
  for (const q of queries) {
    const words = q.split(/\s+/).filter(Boolean);
    if (words.length > 2) out.push(words.slice(0, 2).join(' '), words.slice(-2).join(' '));
    else if (words.length === 2) out.push(...words.filter((w) => w.length > 4));
  }
  return uniq(out).filter((q) => !queries.includes(q)).slice(0, 4);
}

const ABBR = /(?:\b(?:e\.g|i\.e|et al|etc|vs|cf|fig|figs|eq|eqs|sec|tab|ref|refs|no|dr|prof|approx|resp)|\b[A-Z])\.$/i;

export function splitSentences(text) {
  const out = [];
  let cur = '';
  for (const piece of squash(text).split(/(?<=[.!?]["')\]]?)\s+(?=["'(\[]?[\p{Lu}\p{N}])/u)) {
    cur = cur ? `${cur} ${piece}` : piece;
    if (!ABBR.test(cur)) { out.push(cur); cur = ''; }
  }
  if (cur) out.push(cur);
  return out;
}

/** Pack paragraphs into sentence-aligned chunks with one sentence of overlap. */
export function chunkSections(sections, { size = 900 } = {}) {
  const chunks = [];
  for (const { heading, paragraphs } of sections) {
    let cur = [];
    let len = 0;
    let fresh = 0;
    const flush = () => {
      if (fresh && len > 60) chunks.push({ heading, text: cur.join(' ') });
      cur = cur.slice(-1).filter((s) => s.length < size / 3);
      len = cur.reduce((n, s) => n + s.length, 0);
      fresh = 0;
    };
    for (const s of paragraphs.flatMap(splitSentences)) {
      if (fresh && len + s.length > size) flush();
      cur.push(s.slice(0, size * 1.5));
      len += s.length;
      fresh++;
    }
    flush();
  }
  return chunks;
}

/** BM25 scores of each text for a query. */
export function bm25(query, texts, k1 = 1.4, b = 0.75) {
  const docs = texts.map(tokenize);
  const avg = docs.reduce((n, d) => n + d.length, 0) / (docs.length || 1) || 1;
  const counts = docs.map((d) => {
    const m = new Map();
    for (const t of d) m.set(t, (m.get(t) || 0) + 1);
    return m;
  });
  const terms = uniq(keywords(query));
  const idf = terms.map((t) => {
    const n = counts.filter((c) => c.has(t)).length;
    return Math.log(1 + (docs.length - n + 0.5) / (n + 0.5));
  });
  return counts.map((c, i) => terms.reduce((sum, t, j) => {
    const f = c.get(t) || 0;
    return sum + (idf[j] * f * (k1 + 1)) / (f + k1 * (1 - b + (b * docs[i].length) / avg));
  }, 0));
}

/** Dot product; the embeddings are already normalised, so this is cosine similarity. */
export const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

/** Indices sorted by score, best first. */
export const order = (scores) => scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);

/** Reciprocal rank fusion of several score lists over the same items. */
export function fuse(scoreLists, k = 60) {
  const out = new Array(scoreLists[0]?.length || 0).fill(0);
  for (const scores of scoreLists) order(scores).forEach((i, rank) => { out[i] += 1 / (k + rank + 1); });
  return out;
}

export function jaccard(a, b) {
  const A = new Set(keywords(a));
  const B = new Set(keywords(b));
  let n = 0;
  for (const t of A) if (B.has(t)) n++;
  return n / (A.size + B.size - n || 1);
}

/** Numbers in a claim that never appear in its evidence. Citation markers are ignored. */
export function missingNumbers(claim, evidence) {
  const nums = (s) => (s.replace(/(?<=\d),(?=\d{3})/g, '').match(/\d+(?:\.\d+)?/g) || []).map(Number);
  const have = new Set(nums(evidence));
  return uniq(nums(claim.replace(/\[[\d,\s]+\]/g, ''))).filter((n) => !have.has(n));
}

/** Excerpt numbers cited in a sentence, e.g. "[2][5]" or "[2, 5]". */
export const citedIds = (s) => uniq([...s.matchAll(/\[(\d+(?:\s*,\s*\d+)*)\]/g)]
  .flatMap((m) => m[1].split(',').map(Number)));

/** Sentences of a markdown review that carry a citation, i.e. the claims worth checking. */
export function citedSentences(markdown) {
  return markdown.split('\n')
    .filter((l) => !/^\s*#/.test(l))
    .flatMap((l) => splitSentences(l.replace(/^\s*(?:[-*]|\d+\.)\s+/, '').replace(/([.!?])\s*((?:\[[\d,\s]+\]\s*)+)/g, ' $2$1 ')))
    .map((s) => ({ text: squash(s), ids: citedIds(s) }))
    .filter((s) => s.ids.length);
}

const texEscape = (s) => squash(s).replace(/\\/g, '').replace(/([&%$#_])/g, '\\$1');

export function bibKey(p) {
  const last = (p.authors[0] || 'anon').trim().split(/\s+/).pop()
    .normalize('NFD').replace(/[^A-Za-z]/g, '').toLowerCase() || 'anon';
  const word = keywords(p.title)[0]?.replace(/[^a-z0-9]/g, '') || 'paper';
  return `${last}${p.year || 'nd'}${word}`;
}

export function bibtex(papers) {
  const seen = new Map();
  return papers.map((p) => {
    const base = bibKey(p);
    const n = seen.get(base) || 0;
    seen.set(base, n + 1);
    const key = n ? base + String.fromCharCode(97 + n) : base;
    const fields = [
      ['title', `{${texEscape(p.title)}}`],
      ['author', p.authors.map(texEscape).join(' and ')],
      ['year', p.year],
      ['journal', p.venue && texEscape(p.venue)],
      ['eprint', p.arxivId],
      ['archivePrefix', p.arxivId && 'arXiv'],
      ['doi', p.doi],
      ['url', p.url],
    ].filter(([, v]) => v);
    return `@${p.arxivId ? 'misc' : 'article'}{${key},\n${fields.map(([k, v]) => `  ${k} = {${v}}`).join(',\n')}\n}`;
  }).join('\n\n');
}
