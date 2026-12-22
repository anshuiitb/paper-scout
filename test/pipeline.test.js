import assert from 'node:assert/strict';
import test from 'node:test';
import { parseJson } from '../js/llm.js';
import { checkClaims, research } from '../js/pipeline.js';
import { abstractFromIndex, dedupe } from '../js/sources.js';
import { keywords } from '../js/text.js';

// Stand-in for the neural models: word overlap, shifted so that no overlap scores below zero.
const rerank = async (pairs) => pairs.map(([q, d]) => keywords(q).filter((k) => keywords(d).includes(k)).length * 2 - 1);
const paper = (n) => ({ id: `p${n}`, title: `Reflection tokens study ${n}`, authors: ['A B'], year: '2024', abstract: 'Reflection tokens steer retrieval.', url: 'https://x' });
const body = 'Reflection tokens let the model decide when retrieval is needed during generation. The approach reaches 54.9 accuracy on the PopQA benchmark in our experiments.';

function setup(over = {}) {
  const log = [];
  const deps = {
    searchPapers: async () => ({ papers: [1, 2, 3].map(paper), failed: [] }),
    fetchSections: async () => ({ sections: [{ heading: 'Method', paragraphs: [body] }], full: true }),
    loadModels: async () => true,
    embed: async (xs) => xs.map(() => [1, 0]),
    rerank,
    ...over,
  };
  const ui = {
    stage: (n, s) => log.push(`${n}:${s}`), note: (n) => log.push(`note:${n}`),
    gate: async (n, d) => { log.push(`gate:${n}`); return n === 'papers' ? d.filter((p) => p.selected) : d; },
  };
  return { deps, ui, log };
}

test('without a language model, produces cited direct quotes and stops at both gates', async () => {
  const { deps, ui, log } = setup();
  const r = await research('How do reflection tokens work?', deps, ui);
  assert.equal(r.mode, 'quoted');
  assert.ok(r.themes[0].quotes.every((q) => r.evidence[q.id - 1].text.includes(q.text)));
  assert.deepEqual(log.filter((l) => l.startsWith('gate')), ['gate:plan', 'gate:papers']);
  assert.match(r.bibtex, /@article/);
});
test('widens the search once when little is found', async () => {
  let calls = 0;
  const { deps, ui } = setup({ searchPapers: async (q) => { calls++; return { papers: q.length > 1 ? [1, 2, 3].map(paper) : [paper(1)], failed: [] }; } });
  await research('reflection tokens retrieval', deps, ui);
  assert.equal(calls, 2);
});
test('reports aspects with no evidence instead of guessing', async () => {
  const { deps, ui } = setup();
  const r = await research('How do reflection tokens work, and what causes volcanic eruptions underwater?', deps, ui);
  assert.equal(r.unanswered.length, 1);
  assert.match(r.unanswered[0], /volcanic/);
});
test('falls back to quotes when the language model fails', async () => {
  const boom = async () => { throw new Error('quota'); };
  const { deps, ui, log } = setup({ llm: {}, llmPlan: boom, llmReview: boom });
  assert.equal((await research('How do reflection tokens work?', deps, ui)).mode, 'quoted');
  assert.equal(log.filter((l) => l.includes('quota')).length, 2);
});
test('claim check catches wrong numbers, missing sources and unsupported text', async () => {
  const claims = await checkClaims(
    'Reflection tokens decide when retrieval is needed [1]. It reaches 71.3 accuracy on PopQA [1]. Bananas are yellow fruit [1]. Reflection tokens work [7].',
    [{ text: body }], rerank);
  assert.deepEqual(claims.map((c) => c.ok), [true, false, false, false]);
});
test('no results and aborts surface as errors', async () => {
  const none = setup({ searchPapers: async () => ({ papers: [], failed: [] }) });
  await assert.rejects(research('reflection tokens', none.deps, none.ui), /No papers matched/);
  const stopped = setup({ signal: AbortSignal.abort() });
  await assert.rejects(research('reflection tokens', stopped.deps, stopped.ui), { name: 'AbortError' });
});
test('helpers parse real-world shapes', () => {
  assert.deepEqual(parseJson('Sure:\n```json\n{"a":1}\n```'), { a: 1 });
  assert.equal(abstractFromIndex({ world: [1], Hello: [0] }), 'Hello world');
  const merged = dedupe([{ id: 'x', title: 'A b.', abstract: 'z' }, { id: 'arxiv:1', arxivId: '1', title: 'a B', abstract: 'z' }]);
  assert.deepEqual(merged.map((p) => p.id), ['arxiv:1']);
});
