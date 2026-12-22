// The research agent: plan, search, rank, read, retrieve, write, check, cite.
import {
  bibtex, bm25, broadenQueries, chunkSections, citedSentences, dot, fuse, heuristicPlan, jaccard, keywords,
  missingNumbers, order, splitSentences,
} from './text.js';

export const LIMITS = {
  minPapers: 3, prerank: 24, shortlist: 12, preselect: 5, maxPapers: 8, minChunks: 5, candidatesPerPaper: 16, rerank: 30, evidence: 12,
  // Cross-encoder logits. Zero is the natural yes/no boundary for relevance.
  supported: -0.5, relevant: 0,
};

/**
 * @param question  the reader's question
 * @param deps      { searchPapers, fetchSections, loadModels, embed, rerank, llmPlan, llmReview, llm, signal }
 * @param ui        { stage(name, status, detail), note(text), gate(name, data) => Promise<edited data> }
 */
export async function research(question, deps, ui) {
  const { signal, llm } = deps;
  const check = () => signal?.throwIfAborted();
  const stage = (name, status, detail) => { check(); ui.stage(name, status, detail); };

  // 1. Plan
  stage('plan', 'active', 'Breaking the question down');
  let plan;
  if (llm) {
    try { plan = await deps.llmPlan(llm, question, signal); } catch (e) {
      check();
      ui.note(`Planned without the language model. ${e.message}`);
    }
  }
  plan ??= heuristicPlan(question);
  stage('plan', 'waiting', 'Waiting for your approval');
  plan = await ui.gate('plan', plan);
  stage('plan', 'done', `${plan.queries.length} searches`);

  // Fetch the models while the search runs.
  const models = deps.loadModels((p) => ui.models?.(p));
  models.catch(() => {});

  // 2. Search, widening once if too little comes back
  stage('search', 'active', 'Searching arXiv, OpenAlex and Europe PMC');
  let { papers, failed } = await deps.searchPapers(plan.queries, signal);
  if (papers.length < LIMITS.minPapers) {
    const wider = broadenQueries(plan.queries);
    if (wider.length) {
      stage('search', 'active', 'Few results, widening the search');
      ({ papers, failed } = await deps.searchPapers([...plan.queries, ...wider], signal));
      ui.note(`Few papers matched, so I also searched for: ${wider.join('; ')}.`);
    }
  }
  if (failed.length) ui.note(`${failed.join(' and ')} did not respond. Results come from the other sources.`);
  if (!papers.length) throw new Error('No papers matched. Try simpler search terms, or check your connection.');
  stage('search', 'done', `${papers.length} papers found`);

  // 3. Rank
  stage('rank', 'active', 'Loading ranking models');
  await models;
  stage('rank', 'active', 'Scoring papers against your question');
  // Score against the best-matching aspect, so a paper that answers one part well is not buried.
  const targets = [question, ...plan.aspects.filter((a) => a !== question)];
  const best = async (texts, qs, onProgress) => {
    const flat = await deps.rerank(qs.flatMap((q) => texts.map((t) => [q, t])), onProgress);
    return texts.map((_, i) => Math.max(...qs.map((_q, j) => flat[j * texts.length + i])));
  };
  const abstracts = papers.map((p) => `${p.title}. ${p.abstract}`);
  const pre = order(fuse(targets.map((t) => bm25(t, abstracts)))).slice(0, LIMITS.prerank);
  const scores = await best(pre.map((i) => abstracts[i]), targets.slice(0, 4),
    (d, n) => stage('rank', 'active', `Scoring papers, ${Math.round((d / n) * 100)}%`));
  let shortlist = order(scores).slice(0, LIMITS.shortlist).map((i) => ({ ...papers[pre[i]], score: scores[i] }));
  shortlist = shortlist.map((p, i) => ({ ...p, selected: i < LIMITS.preselect && (i < 2 || p.score > LIMITS.relevant) }));
  stage('rank', 'waiting', 'Waiting for your selection');
  const chosen = (await ui.gate('papers', shortlist)).slice(0, LIMITS.maxPapers);
  stage('rank', 'done', `${chosen.length} papers chosen`);

  // 4. Read
  stage('read', 'active', `Opening ${chosen.length} papers`);
  let opened = 0;
  const chunks = (await Promise.all(chosen.map(async (paper) => {
    const { sections, full } = await deps.fetchSections(paper, signal);
    paper.full = full;
    stage('read', 'active', `${++opened} of ${chosen.length} papers read`);
    return chunkSections(sections).map((c) => ({ ...c, paper }));
  }))).flat();
  if (!chunks.length) throw new Error('None of the chosen papers had readable text. Choose different papers.');
  const abstractsOnly = chosen.filter((p) => !p.full).length;
  if (chunks.length < LIMITS.minChunks) ui.note('Very little text was available, so this review rests on thin evidence.');
  stage('read', 'done', `${chunks.length} passages${abstractsOnly ? `, ${abstractsOnly} from abstract only` : ''}`);

  // 5. Retrieve: keywords narrow each paper, embeddings fuse in meaning, the cross-encoder decides
  stage('retrieve', 'active', 'Finding relevant passages');
  const lexical = fuse(targets.map((t) => bm25(t, chunks.map((c) => c.text))));
  const candidates = chosen.flatMap((p) => order(lexical).filter((i) => chunks[i].paper === p).slice(0, LIMITS.candidatesPerPaper));
  const vectors = await deps.embed([...targets, ...candidates.map((i) => chunks[i].text)],
    (d, n) => stage('retrieve', 'active', `Comparing passages, ${Math.round((d / n) * 100)}%`));
  const passageVectors = vectors.slice(targets.length);
  const fused = fuse([
    candidates.map((i) => lexical[i]),
    ...targets.map((_, t) => passageVectors.map((v) => dot(v, vectors[t]))),
  ]);
  const pool = order(fused).slice(0, LIMITS.rerank).map((i) => chunks[candidates[i]]);
  stage('retrieve', 'active', 'Re-ranking the best passages');
  const poolScores = await best(pool.map((c) => c.text), targets.slice(0, 4));
  const evidence = order(poolScores).slice(0, LIMITS.evidence).map((i) => ({ ...pool[i], score: poolScores[i] }));
  stage('retrieve', 'done', `${evidence.length} passages kept`);

  // 6. Write
  stage('write', 'active', llm ? 'Writing the review' : 'Selecting key findings');
  let result;
  if (llm) {
    try {
      result = { mode: 'written', ...await deps.llmReview(llm, question, plan.aspects, evidence, signal) };
    } catch (e) {
      check();
      ui.note(`The language model could not write the review, so key passages are quoted instead. ${e.message}`);
    }
  }
  result ??= await quoteReview(plan.aspects, evidence, deps.rerank);
  stage('write', 'done', result.mode === 'written' ? 'Review written' : 'Findings quoted from the papers');

  // 7. Check
  if (result.mode === 'written') {
    stage('check', 'active', 'Checking claims against their sources');
    result.claims = await checkClaims(result.review, evidence, deps.rerank);
    const ok = result.claims.filter((c) => c.ok).length;
    stage('check', 'done', result.claims.length ? `${ok} of ${result.claims.length} claims supported` : 'No cited claims to check');
  } else {
    stage('check', 'done', 'Not needed, every line is a direct quote');
  }

  return { question, aspects: plan.aspects, papers: chosen, evidence, bibtex: bibtex(chosen), ...result };
}

/** Review without a language model: the best sentences for each aspect, quoted and cited. */
export async function quoteReview(aspects, evidence, rerank, perAspect = 4) {
  const seen = new Set();
  const sentences = evidence.flatMap((e, i) => splitSentences(e.text)
    .filter((s) => s.length > 50 && s.length < 480 && keywords(s).length > 5 && /[.!?]["')\]]?$/.test(s))
    .filter((s) => !seen.has(s) && seen.add(s))
    .map((text) => ({ text, id: i + 1 })));
  const flat = await rerank(aspects.flatMap((a) => sentences.map((s) => [a, s.text])));
  const used = [];
  const unanswered = [];
  const themes = [];
  aspects.forEach((aspect, a) => {
    const picked = [];
    const perPaper = new Map();
    for (const i of order(sentences.map((_, k) => flat[a * sentences.length + k]))) {
      if (picked.length === perAspect || flat[a * sentences.length + i] < LIMITS.relevant) break;
      const s = sentences[i];
      const paper = evidence[s.id - 1].paper.id;
      if ((perPaper.get(paper) || 0) >= 2 || used.some((u) => jaccard(u.text, s.text) > 0.5)) continue;
      perPaper.set(paper, (perPaper.get(paper) || 0) + 1);
      picked.push(s);
      used.push(s);
    }
    if (picked.length) themes.push({ aspect, quotes: picked }); else unanswered.push(aspect);
  });
  return { mode: 'quoted', themes, unanswered, notes: '' };
}

/** A claim passes when a passage it cites matches it and contains every number it states. */
export async function checkClaims(review, evidence, rerank) {
  const claims = citedSentences(review);
  const pairs = [];
  for (const [c, claim] of claims.entries()) {
    claim.ids = claim.ids.filter((id) => evidence[id - 1]);
    const text = claim.text.replace(/\[[\d,\s]+\]/g, '').replace(/[*_`]/g, '');
    for (const id of claim.ids) pairs.push({ c, pair: [text, evidence[id - 1].text] });
  }
  const scores = await rerank(pairs.map((p) => p.pair));
  return claims.map((claim, c) => {
    const score = Math.max(-Infinity, ...scores.filter((_, i) => pairs[i].c === c));
    const missing = missingNumbers(claim.text, claim.ids.map((id) => evidence[id - 1].text).join(' '));
    const reason = !claim.ids.length ? 'It cites a passage that does not exist.'
      : missing.length ? `${missing.join(', ')} does not appear in the cited passage.`
        : score < LIMITS.supported ? 'The cited passage does not clearly say this.' : '';
    return { ...claim, score, ok: !reason, reason };
  });
}
