// Interface: collects the question, shows each stage, runs the two approval steps and renders the report.
import { listModels, llmPlan, llmReview, PROVIDERS } from './llm.js';
import { embed, loadModels, rerank, stopModels } from './models.js';
import { LIMITS, research } from './pipeline.js';
import { fetchSections, searchPapers } from './sources.js';
import { citedIds, squash } from './text.js';

const $ = (id) => document.getElementById(id);
/** Build an element. Strings always become text nodes, so paper and model text can never inject markup. */
function el(tag, props = {}, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids.flat().filter((k) => k !== null && k !== undefined && k !== false));
  return node;
}
const link = (href, text) => el('a', { href: /^https?:/.test(href) ? href : '#', target: '_blank', rel: 'noopener' }, text);
const authorLine = (p) => [
  p.authors.length > 3 ? `${p.authors[0]} et al.` : p.authors.join(', '), p.year, p.venue,
].filter(Boolean).join(', ');

const EXAMPLES = [
  'How does Self-RAG decide when to retrieve, and how does it compare to standard RAG?',
  'What causes hallucination in large language models, and how can it be detected?',
  'How accurate is CRISPR base editing, and what causes off-target effects?',
];
const STAGES = {
  plan: 'Plan', search: 'Search', rank: 'Choose papers', read: 'Read', retrieve: 'Find passages', write: 'Write', check: 'Check claims',
};

let llm = null;
let run = null;

// ---------- Language model settings (kept for this tab only) ----------
try { llm = JSON.parse(sessionStorage.getItem('llm')); } catch { /* storage is unavailable */ }

function saveLlm(value) {
  llm = value;
  try {
    if (value) sessionStorage.setItem('llm', JSON.stringify(value)); else sessionStorage.removeItem('llm');
  } catch { /* storage is unavailable; the key still works until reload */ }
  showLlm();
}
function showLlm() {
  $('open-settings').textContent = llm ? `Model: ${llm.model.split('/').pop()}` : 'Connect a language model';
  $('settings-remove').hidden = !llm;
}
function resetModelField() {
  $('model-field').hidden = true;
  $('settings-save').textContent = 'Connect';
  $('settings-error').textContent = '';
  $('key-link').href = PROVIDERS[$('provider').value].keys;
}
$('provider').append(...Object.entries(PROVIDERS).map(([value, p]) => el('option', { value }, p.name)));
$('provider').onchange = resetModelField;
$('key').oninput = resetModelField;
$('open-settings').onclick = () => {
  if (llm) { $('provider').value = llm.provider; $('key').value = llm.key; }
  resetModelField();
  $('settings').showModal();
};
$('settings-close').onclick = () => $('settings').close();
$('settings-remove').onclick = () => { $('key').value = ''; saveLlm(null); $('settings').close(); };
$('settings-form').onsubmit = async (e) => {
  e.preventDefault();
  const pick = { provider: $('provider').value, key: $('key').value.trim() };
  if (!$('model-field').hidden) {
    saveLlm({ ...pick, model: $('model').value });
    $('settings').close();
    return;
  }
  if (!pick.key) { $('settings-error').textContent = 'Enter an API key.'; return; }
  $('settings-save').disabled = true;
  try {
    const { ids, best } = await listModels(pick);
    $('model').replaceChildren(...ids.map((id) => el('option', { value: id, selected: id === best }, id)));
    $('model-field').hidden = false;
    $('settings-save').textContent = 'Use this model';
    $('settings-error').textContent = '';
  } catch (err) {
    $('settings-error').textContent = err instanceof TypeError ? 'Could not reach the provider. Check your connection.' : err.message;
  } finally {
    $('settings-save').disabled = false;
  }
};

// ---------- Approval steps ----------
function show(...nodes) {
  $('panel').replaceChildren(...nodes.filter(Boolean));
}

const lines = (id) => $(id).value.split('\n').map(squash).filter(Boolean);

function planGate(plan, done) {
  const field = (id, label, values) => el('div', { className: 'field' },
    el('label', { htmlFor: id }, label), el('textarea', { id, rows: Math.max(3, values.length + 1), value: values.join('\n') }));
  const error = el('p', { className: 'error' });
  error.setAttribute('role', 'alert');
  const form = el('form', {},
    field('aspects', 'Questions to answer, one per line', plan.aspects),
    field('queries', 'Searches to run, one per line', plan.queries),
    error, el('button', { type: 'submit', className: 'primary' }, 'Search for papers'));
  form.onsubmit = (e) => {
    e.preventDefault();
    const next = { aspects: lines('aspects').slice(0, 5), queries: lines('queries').slice(0, 6) };
    if (!next.aspects.length || !next.queries.length) { error.textContent = 'Keep at least one question and one search.'; return; }
    done(next);
  };
  show(el('h2', {}, 'Check the plan'), el('p', {}, 'Edit anything that looks off before the search starts.'), form);
}

function papersGate(papers, done) {
  const button = el('button', { type: 'submit', className: 'primary' });
  const boxes = papers.map((p) => el('input', { type: 'checkbox', checked: p.selected }));
  const update = () => {
    const n = boxes.filter((b) => b.checked).length;
    button.disabled = !n;
    button.textContent = n ? `Read ${n} ${n === 1 ? 'paper' : 'papers'}` : 'Choose at least one paper';
    for (const b of boxes) b.disabled = !b.checked && n >= LIMITS.maxPapers;
  };
  const list = el('ul', { className: 'papers' }, papers.map((p, i) => el('li', {},
    el('label', {}, boxes[i], el('b', {}, p.title), el('small', {}, authorLine(p))),
    el('details', {}, el('summary', {}, 'Abstract'), el('p', {}, p.abstract), link(p.url, 'Open paper')))));
  const form = el('form', { onchange: update }, list, el('div', { className: 'row' }, button));
  form.onsubmit = (e) => { e.preventDefault(); done(papers.filter((_, i) => boxes[i].checked)); };
  update();
  show(el('h2', {}, 'Choose what to read'),
    el('p', {}, `Best matches come first. Choose up to ${LIMITS.maxPapers}.`), form);
}

// ---------- Report ----------
/** Minimal markdown to DOM: headings, lists, paragraphs, bold, italics and citation buttons. */
function inline(text, cite) {
  return text.split(/(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|\[\d+(?:\s*,\s*\d+)*\])/).filter(Boolean).flatMap((t) => {
    if (/^\*\*/.test(t)) return el('strong', {}, inline(t.slice(2, -2), cite));
    if (/^\*[^*]/.test(t) && t.endsWith('*')) return el('em', {}, t.slice(1, -1));
    if (/^\[\d/.test(t)) return citedIds(t).map(cite);
    return t;
  });
}
function markdown(src, cite) {
  const out = [];
  for (const raw of src.split('\n')) {
    const line = raw.trim();
    if (!line) continue;
    const heading = /^#+\s+(.*)/.exec(line);
    const item = /^(?:[-*]|\d+\.)\s+(.*)/.exec(line);
    if (heading) out.push(el('h3', {}, inline(heading[1], cite)));
    else if (item) {
      if (out.at(-1)?.tagName !== 'UL') out.push(el('ul'));
      out.at(-1).append(el('li', {}, inline(item[1], cite)));
    } else out.push(el('p', {}, inline(line, cite)));
  }
  return out;
}

function asMarkdown(r) {
  const body = r.mode === 'written' ? r.review
    : r.themes.map((t) => `## ${t.aspect}\n\n${t.quotes.map((q) => `> ${q.text} [${q.id}]`).join('\n\n')}`).join('\n\n');
  const cited = r.evidence.map((e, i) => `[${i + 1}] ${e.paper.title}, ${e.heading}. ${e.paper.url}`).join('\n\n');
  const gaps = r.unanswered.length ? `\n\n## Not answered by these papers\n\n${r.unanswered.map((u) => `- ${u}`).join('\n')}` : '';
  const flagged = (r.claims || []).filter((c) => !c.ok);
  const flags = flagged.length ? `\n\n## Claims to double-check\n\n${flagged.map((c) => `- ${c.text} (${c.reason})`).join('\n')}` : '';
  return `# ${r.question}\n\n${body}${gaps}${flags}${r.notes ? `\n\n${r.notes}` : ''}\n\n## Passages cited\n\n${cited}\n`;
}

function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/plain' }));
  el('a', { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function report(r) {
  const source = el('aside', { className: 'source idle' });
  source.setAttribute('aria-live', 'polite');
  source.append(el('h3', {}, 'Sources'), el('p', {}, 'Select a number in the review to see the passage behind it.'));
  const buttons = [];
  const press = (id) => buttons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.id === String(id))));
  const cite = (id) => {
    const e = r.evidence[id - 1];
    if (!e) return el('span', { className: 'flag', title: 'This passage does not exist' }, `[${id}]`);
    const b = el('button', { type: 'button', className: 'cite' }, String(id));
    b.dataset.id = id;
    b.setAttribute('aria-label', `Source ${id}: ${e.paper.title}`);
    b.setAttribute('aria-pressed', 'false');
    b.onclick = () => {
      press(id);
      source.classList.remove('idle');
      const close = el('button', { type: 'button', onclick: () => { source.classList.add('idle'); press(null); b.focus(); } }, 'Close');
      // Highlight the quoted sentence inside its passage when there is one.
      const quote = b.closest('blockquote')?.dataset.quote;
      const at = quote ? e.text.indexOf(quote) : -1;
      const passage = at < 0 ? [e.text] : [e.text.slice(0, at), el('mark', {}, quote), e.text.slice(at + quote.length)];
      source.replaceChildren(close, el('h3', {}, `${id}. ${e.paper.title}`), el('p', {}, authorLine(e.paper)),
        el('p', {}, `Section: ${e.heading}`), el('p', { className: 'passage' }, passage), link(e.paper.url, 'Open paper'));
      source.scrollTop = 0;
    };
    buttons.push(b);
    return b;
  };

  const review = el('article', { className: 'review' });
  let verdict = null;
  if (r.mode === 'written') {
    review.append(...markdown(r.review, cite));
    const bad = r.claims.filter((c) => !c.ok);
    verdict = el('div', { className: 'verdict' }, el('p', {}, r.claims.length
      ? `${r.claims.length - bad.length} of ${r.claims.length} cited claims match the passage they cite. This is an automatic check, so read the source before relying on a claim.`
      : 'This review has no citations, so its claims could not be checked.'));
    if (bad.length) {
      verdict.append(el('details', { open: true }, el('summary', {}, `${bad.length} to double-check`),
        el('ul', {}, bad.map((c) => el('li', {}, inline(c.text, cite), el('span', { className: 'reason' }, c.reason))))));
    }
  } else {
    verdict = el('div', { className: 'verdict' }, el('p', {}, 'These are direct quotes. Connect a language model to get a written review.'));
    for (const t of r.themes) {
      review.append(el('h3', {}, t.aspect));
      for (const q of t.quotes) {
        const e = r.evidence[q.id - 1];
        const block = el('blockquote', {}, q.text, ' ', cite(q.id), el('cite', {}, `${e.paper.title} (${e.paper.year})`));
        block.dataset.quote = q.text;
        review.append(block);
      }
    }
    if (!r.themes.length) review.append(el('p', {}, 'No passage in these papers clearly answers your question. Try different papers or a narrower question.'));
  }
  if (r.unanswered.length && (r.themes?.length ?? 1)) {
    review.append(el('div', { className: 'gaps' }, el('strong', {}, 'Not answered by these papers'), el('ul', {}, r.unanswered.map((u) => el('li', {}, u)))));
  }
  if (r.notes) review.append(el('p', { className: 'gaps' }, r.notes));

  const copy = el('button', { type: 'button' }, 'Copy BibTeX');
  copy.onclick = async () => {
    try { await navigator.clipboard.writeText(r.bibtex); copy.textContent = 'Copied'; } catch { copy.textContent = 'Copy failed, use Download'; }
    setTimeout(() => { copy.textContent = 'Copy BibTeX'; }, 2000);
  };
  show(verdict, el('div', { className: 'report' }, review, source),
    el('div', { className: 'row' },
      el('button', { type: 'button', className: 'primary', onclick: () => download('review.md', asMarkdown(r)) }, 'Download review'),
      el('button', { type: 'button', onclick: () => download('references.bib', `${r.bibtex}\n`) }, 'Download BibTeX'), copy,
      el('button', { type: 'button', onclick: reset }, 'New question')),
    el('section', { className: 'after' }, el('h2', {}, 'Papers read'),
      el('ol', {}, r.papers.map((p) => el('li', {}, link(p.url, p.title),
        el('small', {}, `${authorLine(p)}. ${p.full ? 'Full text' : 'Abstract only'}`))))),
    el('details', { className: 'after' }, el('summary', {}, 'BibTeX'), el('pre', {}, r.bibtex)));
}

// ---------- Run control ----------
function reset() {
  run?.abort();
  run = null;
  stopModels();
  $('run').hidden = true;
  $('ask').hidden = false;
  $('question').focus();
}

async function start(question) {
  run?.abort();
  const mine = run = new AbortController();
  const { signal } = mine;
  const auto = $('autopilot').checked;
  $('ask').hidden = true;
  $('run').hidden = false;
  $('stop').textContent = 'Stop';
  $('run-question').textContent = question;
  $('notes').replaceChildren();
  show();
  const rows = Object.fromEntries(Object.entries(STAGES).map(([k, label]) => [k, el('li', {}, el('b', {}, label), el('span'))]));
  $('stages').replaceChildren(...Object.values(rows));
  let current = 'plan';

  const ui = {
    stage(name, status, detail) {
      current = name;
      rows[name].className = status;
      if (status === 'done') rows[name].removeAttribute('aria-current'); else rows[name].setAttribute('aria-current', 'step');
      rows[name].lastChild.textContent = detail;
    },
    note: (text) => $('notes').append(el('p', {}, text)),
    models: ({ loaded, total }) => {
      if (signal.aborted || current !== 'rank' || !total || loaded >= total) return;
      rows.rank.lastChild.textContent = `Loading ranking models, ${Math.round(loaded / 1e6)} of ${Math.round(total / 1e6)} MB`;
    },
    gate(name, data) {
      if (auto) return Promise.resolve(name === 'papers' ? data.filter((p) => p.selected) : data);
      return new Promise((resolve, reject) => {
        signal.addEventListener('abort', () => reject(signal.reason), { once: true });
        const done = (value) => { show(); resolve(value); };
        (name === 'plan' ? planGate : papersGate)(data, done);
        $('panel').focus({ preventScroll: true });
      });
    },
  };

  try {
    const result = await research(question, { searchPapers, fetchSections, loadModels, embed, rerank, llmPlan, llmReview, llm, signal }, ui);
    if (signal.aborted) return;
    report(result);
    $('stop').textContent = 'New question';
  } catch (e) {
    if (signal.aborted) return;
    console.error(e);
    rows[current].className = '';
    rows[current].lastChild.textContent = 'Stopped here';
    $('stop').textContent = 'New question';
    show(el('h2', {}, 'This search could not finish'), el('p', {}, e.message),
      el('button', { type: 'button', className: 'primary', onclick: () => start(question) }, 'Try again'));
  }
}

$('stop').onclick = reset;
$('ask-form').onsubmit = (e) => {
  e.preventDefault();
  const q = squash($('question').value);
  if (q) start(q);
};
$('question').onkeydown = (e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) $('ask-form').requestSubmit(); };
$('examples').append(...EXAMPLES.map((q) => el('li', {}, el('button', { type: 'button', onclick: () => { $('question').value = q; $('question').focus(); } }, q))));
showLlm();
