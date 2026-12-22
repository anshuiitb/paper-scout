import assert from 'node:assert/strict';
import test from 'node:test';
import * as t from '../js/text.js';

test('splits a compound question into aspects with usable queries', () => {
  const { aspects, queries } = t.heuristicPlan('Can you explain the Self-RAG architecture, how the critique tokens work, and compare its performance to standard RAG models?');
  assert.equal(aspects.length, 3);
  assert.ok(queries.some((q) => q.includes('self-rag')));
  assert.ok(queries.every((q) => !/\b(can|you|how|explain)\b/.test(q)));
});
test('later parts name the topic instead of a pronoun', () => {
  const p = t.heuristicPlan('How does Self-RAG decide when to retrieve, and how does it compare to standard RAG?');
  assert.deepEqual(p.aspects, ['How does Self-RAG decide when to retrieve', 'How does Self-RAG compare to standard RAG']);
  assert.equal(new Set(p.queries.map((q) => q.split(' ').sort().join())).size, p.queries.length);
});
test('always yields an aspect, even for odd input', () => {
  assert.deepEqual(t.splitAspects('what is it'), ['what is it']);
  assert.equal(t.splitAspects('CRISPR').length, 1);
});
test('broadened queries are new and shorter', () => {
  const out = t.broadenQueries(['self-adaptive rag critique tokens']);
  assert.deepEqual(out, ['self-adaptive rag', 'critique tokens']);
});
test('sentence splitting survives abbreviations and decimals', () => {
  assert.deepEqual(t.splitSentences('Asai et al. Show 54.9 accuracy. It beats e.g. Llama. Done!'),
    ['Asai et al. Show 54.9 accuracy.', 'It beats e.g. Llama.', 'Done!']);
});
test('chunks respect size, keep every sentence and never loop', () => {
  const s = Array.from({ length: 40 }, (_, i) => `Sentence number ${i} says something moderately long about retrieval.`);
  const chunks = t.chunkSections([{ heading: 'H', paragraphs: [s.join(' ')] }]);
  assert.ok(chunks.length > 2 && chunks.every((c) => c.text.length < 1100 && c.heading === 'H'));
  for (const x of s) assert.ok(chunks.some((c) => c.text.includes(x)));
});
test('bm25 and fusion rank the matching text first', () => {
  const a = t.bm25('reflection tokens', ['cats sit', 'reflection tokens guide retrieval', 'tokens cost money']);
  assert.deepEqual(t.order(a), [1, 2, 0]);
  assert.equal(t.order(t.fuse([a, a]))[0], 1);
});
test('flags invented numbers but not citations or thousands separators', () => {
  assert.deepEqual(t.missingNumbers('Scores 54.9 on 1,000 items [3].', 'We reach 54.9 with 1000 items'), []);
  assert.deepEqual(t.missingNumbers('Scores 61.2 [1].', 'We reach 54.9'), [61.2]);
});
test('finds cited sentences whether the marker is before or after the full stop', () => {
  const s = t.citedSentences('## Heading [9]\nFirst claim [1][2]. No source here. Second claim.[3] Third one [4, 5].');
  assert.deepEqual(s.map((x) => x.ids), [[1, 2], [3], [4, 5]]);
});
test('bibtex keys are unique and special characters escaped', () => {
  const p = { title: 'RAG & Friends_2', authors: ['Zoë Müller'], year: '2024', arxivId: '2401.00001', url: 'https://arxiv.org/abs/2401.00001' };
  const b = t.bibtex([p, p]);
  assert.match(b, /@misc\{muller2024rag,/);
  assert.match(b, /@misc\{muller2024ragb,/);
  assert.match(b, /RAG \\& Friends\\_2/);
});
test('simple LaTeX becomes readable', () => {
  assert.equal(t.plainTex('\\sim 13\\%'), '~ 13%');
  assert.equal(t.plainTex('\\mathbf{x}\\leq\\alpha_{1}'), 'x≤α_1');
});
