// Paper search and full text. Every service here allows direct browser requests and needs no key.
import { normalizeTitle, plainTex, squash } from './text.js';

const SKIP_HEADINGS = /^(?:[\dA-Z.\s]*)(?:references|bibliography|acknowledge?ments?|contents|author contributions?|competing interests|funding)\b/i;

async function get(url, { signal, timeout = 20000 } = {}) {
  const limit = AbortSignal.timeout(timeout);
  const res = await fetch(url, { signal: signal ? AbortSignal.any([signal, limit]) : limit });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res;
}

const arxivPaper = (id, o) => ({
  id: `arxiv:${id}`, arxivId: id, url: `https://arxiv.org/abs/${id}`, venue: 'arXiv', ...o,
});

async function searchHuggingFace(q, n, signal) {
  const url = `https://huggingface.co/api/papers/search?limit=${n}&q=${encodeURIComponent(q)}`;
  return (await (await get(url, { signal })).json()).map(({ paper: p }) => arxivPaper(p.id, {
    title: squash(p.title),
    authors: (p.authors || []).map((a) => a.name).filter(Boolean),
    abstract: squash(p.summary),
    year: (p.publishedAt || '').slice(0, 4),
    source: 'arXiv',
  }));
}

export function abstractFromIndex(index) {
  const words = [];
  for (const [w, at] of Object.entries(index || {})) for (const i of at) words[i] = w;
  return squash(words.join(' '));
}

async function searchOpenAlex(q, n, signal) {
  const url = `https://api.openalex.org/works?per-page=${n}&search=${encodeURIComponent(q)}`
    + '&filter=has_abstract:true&select=id,ids,doi,title,authorships,abstract_inverted_index,publication_year,primary_location,locations';
  return (await (await get(url, { signal, timeout: 10000 })).json()).results.map((w) => {
    const base = {
      title: squash((w.title || '').replace(/<[^>]+>/g, '')),
      authors: (w.authorships || []).map((a) => a.author?.display_name).filter(Boolean),
      abstract: abstractFromIndex(w.abstract_inverted_index),
      year: String(w.publication_year || ''),
      source: 'OpenAlex',
    };
    const arxiv = (w.locations || [])
      .map((l) => /arxiv\.org\/(?:abs|pdf)\/(\d{4}\.\d{4,5})/.exec(l.landing_page_url || l.pdf_url || '')?.[1])
      .find(Boolean);
    if (arxiv) return arxivPaper(arxiv, base);
    const pmc = [w.ids?.pmcid, ...(w.locations || []).map((l) => l.landing_page_url)]
      .map((u) => /ncbi\.nlm\.nih\.gov\/(?:pmc\/)?articles\/(?:PMC)?(\d+)/i.exec(u || '')?.[1]).find(Boolean);
    const pmcid = pmc && `PMC${pmc}`;
    const doi = (w.doi || '').replace('https://doi.org/', '');
    return { ...base, id: w.id, pmcid, doi, url: w.doi || w.id, venue: w.primary_location?.source?.display_name || '' };
  });
}

async function searchEuropePmc(q, n, signal) {
  const query = encodeURIComponent(`(${q.replace(/[():"]/g, ' ')}) AND HAS_ABSTRACT:Y AND OPEN_ACCESS:Y`);
  const url = `https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&pageSize=${n}&query=${query}`;
  return (await (await get(url, { signal })).json()).resultList.result.map((r) => ({
    id: `epmc:${r.source}/${r.id}`,
    pmcid: r.pmcid,
    doi: r.doi,
    url: `https://europepmc.org/article/${r.source}/${r.id}`,
    title: squash((r.title || '').replace(/<[^>]+>/g, '').replace(/\.$/, '')),
    authors: (r.authorList?.author || []).map((a) => squash(`${a.firstName || ''} ${a.lastName || a.fullName || ''}`)),
    abstract: squash((r.abstractText || '').replace(/<[^>]+>/g, ' ')),
    year: r.pubYear || '',
    venue: r.journalInfo?.journal?.title || '',
    source: 'Europe PMC',
  }));
}

export const SOURCES = [
  { name: 'arXiv', search: searchHuggingFace, limit: 10 },
  { name: 'OpenAlex', search: searchOpenAlex, limit: 6 },
  { name: 'Europe PMC', search: searchEuropePmc, limit: 4 },
];

/** Merge results, dropping repeats by id or title. A copy with readable full text wins. */
export function dedupe(papers) {
  const out = [];
  const seen = new Map();
  for (const p of papers) {
    if (!p.title || !p.abstract) continue;
    const at = seen.get(p.id) ?? seen.get(normalizeTitle(p.title));
    if (at === undefined) {
      seen.set(p.id, out.length).set(normalizeTitle(p.title), out.length);
      out.push(p);
    } else if ((p.arxivId || p.pmcid) && !out[at].arxivId && !out[at].pmcid) out[at] = p;
  }
  return out;
}

/** Search every source for every query. One failing source never fails the search. */
export async function searchPapers(queries, signal) {
  const failed = new Set();
  const lists = await Promise.all(SOURCES.map(async (s) => {
    const settled = await Promise.allSettled(queries.map((q) => s.search(q, s.limit, signal)));
    if (settled.every((r) => r.status === 'rejected')) failed.add(s.name);
    return settled.flatMap((r) => (r.status === 'fulfilled' ? r.value : []));
  }));
  signal?.throwIfAborted();
  return { papers: dedupe(lists.flat()), failed: [...failed] };
}

function parseArxivHtml(html) {
  const doc = new DOMParser().parseFromString(html, 'text/html');
  for (const m of doc.querySelectorAll('math')) m.replaceWith(plainTex(m.getAttribute('alttext') || m.textContent));
  doc.querySelectorAll('.ltx_bibliography, .ltx_authors, .ltx_note, .ltx_equation, .ltx_equationgroup, .ltx_float, figure table, nav, script, style')
    .forEach((n) => n.remove());
  const sections = new Map();
  for (const p of doc.querySelectorAll('.ltx_abstract p, section p.ltx_p, figcaption')) {
    const host = p.closest('section, .ltx_abstract');
    const heading = host?.matches('.ltx_abstract') ? 'Abstract'
      : squash(host?.querySelector('h2, h3, h4, h5')?.textContent) || 'Body';
    if (SKIP_HEADINGS.test(heading)) continue;
    const text = squash(p.textContent);
    if (text.length < 40) continue;
    if (!sections.has(heading)) sections.set(heading, []);
    sections.get(heading).push(text);
  }
  return [...sections].map(([heading, paragraphs]) => ({ heading, paragraphs }));
}

function parseJats(xml) {
  const doc = new DOMParser().parseFromString(xml, 'text/xml');
  const sections = [];
  for (const sec of doc.querySelectorAll('body sec')) {
    const heading = squash(sec.querySelector(':scope > title')?.textContent) || 'Body';
    if (SKIP_HEADINGS.test(heading)) continue;
    const paragraphs = [...sec.querySelectorAll(':scope > p')].map((p) => squash(p.textContent)).filter((t) => t.length > 40);
    if (paragraphs.length) sections.push({ heading, paragraphs });
  }
  return sections;
}

// NCBI allows three requests a second without a key, so calls are spaced out.
let ncbiSlot = 0;
async function ncbiTurn() {
  const now = Date.now();
  ncbiSlot = Math.max(now, ncbiSlot + 400);
  await new Promise((r) => { setTimeout(r, ncbiSlot - now); });
}

/** Two archives hold the same papers and either can be slow, so the first readable copy wins. */
async function fetchPmc(pmcid, signal) {
  const winner = new AbortController();
  const both = AbortSignal.any([signal, winner.signal].filter(Boolean));
  const read = async (url) => {
    const sections = parseJats(await (await get(url, { signal: both, timeout: 30000 })).text());
    if (!sections.length) throw new Error('No readable text');
    return sections;
  };
  try {
    return await Promise.any([
      read(`https://www.ebi.ac.uk/europepmc/webservices/rest/${pmcid}/fullTextXML`),
      ncbiTurn().then(() => read(`https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=${pmcid.slice(3)}`)),
    ]);
  } finally {
    winner.abort();
  }
}

/** Full text as headed sections, falling back to the abstract when no readable copy exists. */
export async function fetchSections(paper, signal) {
  try {
    let sections = [];
    if (paper.arxivId) {
      sections = parseArxivHtml(await (await get(`https://arxiv.org/html/${paper.arxivId}`, { signal, timeout: 25000 })).text());
    } else if (paper.pmcid) {
      sections = await fetchPmc(paper.pmcid, signal);
    }
    if (sections.length > 1) return { sections, full: true };
  } catch {
    signal?.throwIfAborted();
  }
  return { sections: [{ heading: 'Abstract', paragraphs: [paper.abstract] }], full: false };
}
