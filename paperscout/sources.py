"""Paper search and full text from free services that need no API key."""

import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, as_completed, wait
from typing import NotRequired, TypedDict
from warnings import filterwarnings

import httpx
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from langsmith import traceable
from langsmith.utils import ContextThreadPoolExecutor

from .cache import Cache
from .config import SEARCH_SECONDS
from .guardrails import clean_text, safe_url
from .text import normalize_title, squash, tokenize

filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


class Paper(TypedDict):
    id: str
    title: str
    authors: list[str]
    abstract: str
    year: str
    venue: str
    url: str
    arxiv_id: NotRequired[str]
    pmcid: NotRequired[str]
    doi: NotRequired[str]
    score: NotRequired[float]
    named: NotRequired[bool]  # the question names this paper
    full_text: NotRequired[bool]


# The only websites this app contacts for papers. Redirects are checked too.
HOSTS = {"huggingface.co", "export.arxiv.org", "arxiv.org", "www.ebi.ac.uk", "eutils.ncbi.nlm.nih.gov"}
MAX_BYTES = 12_000_000  # a larger page could use up a small server's memory


def _check_host(request: httpx.Request) -> None:
    if request.url.scheme != "https" or request.url.host not in HOSTS:
        raise httpx.RequestError(f"{request.url.host} is not an allowed source", request=request)


# A connection that has not opened in 3 seconds rarely will, so try a new one instead of waiting.
client = httpx.Client(timeout=20, follow_redirects=True, headers={"User-Agent": "paper-scout/2.0"},
                      event_hooks={"request": [_check_host]},
                      transport=httpx.HTTPTransport(retries=2))


def _get(url: str, timeout: float = 20, **params) -> httpx.Response:
    with client.stream("GET", url, params=params or None, timeout=httpx.Timeout(timeout, connect=3)) as response:
        response.raise_for_status()
        body = bytearray()
        for part in response.iter_bytes():
            body += part
            if len(body) > MAX_BYTES:
                raise httpx.RequestError("The page is too large", request=response.request)
        kind = {"content-type": response.headers.get("content-type", "")}
        return httpx.Response(response.status_code, headers=kind, content=bytes(body), request=response.request)


def _strip_tags(text: str | None) -> str:
    return squash(re.sub(r"<[^>]+>", " ", text or ""))


def _arxiv(arxiv_id: str, **fields) -> Paper:
    return {"id": f"arxiv:{arxiv_id}", "arxiv_id": arxiv_id, "venue": "arXiv",
            "url": f"https://arxiv.org/abs/{arxiv_id}", **fields}


# ---------- Search ----------

def search_arxiv(query: str) -> list[Paper]:
    """arXiv papers from Hugging Face, whose search understands meaning, or from arXiv itself if that is busy."""
    try:
        return _search_hugging_face(query)
    except httpx.HTTPError:
        return _search_arxiv_api(query)


def _search_arxiv_api(query: str) -> list[Paper]:
    words = " AND ".join(f"all:{w}" for w in tokenize(query))
    feed = BeautifulSoup(_get("https://export.arxiv.org/api/query", timeout=10, search_query=words, max_results=8,
                              sortBy="relevance").text, "lxml-xml")
    papers = []
    for entry in feed.find_all("entry"):
        found = re.search(r"arxiv\.org/abs/(.+?)(?:v\d+)?$", entry.id.get_text(strip=True))
        if found:
            papers.append(_arxiv(found[1], title=squash(entry.title.get_text()), abstract=squash(entry.summary.get_text()),
                                 authors=[squash(a.find("name").get_text()) for a in entry.find_all("author")],
                                 year=entry.published.get_text()[:4]))
    return papers


def _search_hugging_face(query: str) -> list[Paper]:
    return [_arxiv(p["id"], title=squash(p.get("title")), abstract=squash(p.get("summary")),
                   authors=[a["name"] for a in p.get("authors") or [] if a.get("name")],
                   year=(p.get("publishedAt") or "")[:4])
            for p in (row["paper"] for row in _get("https://huggingface.co/api/papers/search", q=query, limit=10).json())]


def search_europe_pmc(query: str) -> list[Paper]:
    safe = re.sub(r'[():"]', " ", query)
    data = _get("https://www.ebi.ac.uk/europepmc/webservices/rest/search", format="json", resultType="core",
                pageSize=8, query=f"({safe}) AND HAS_ABSTRACT:Y AND OPEN_ACCESS:Y").json()
    return [{
        "id": f"epmc:{r['source']}/{r['id']}",
        "title": _strip_tags(r.get("title")).rstrip("."),
        "authors": [squash(f"{a.get('firstName', '')} {a.get('lastName') or a.get('fullName') or ''}")
                    for a in (r.get("authorList") or {}).get("author", [])],
        "abstract": _strip_tags(r.get("abstractText")),
        "year": r.get("pubYear", ""),
        "venue": ((r.get("journalInfo") or {}).get("journal") or {}).get("title", ""),
        "url": f"https://europepmc.org/article/{r['source']}/{r['id']}",
        "doi": r.get("doi", ""), "pmcid": r.get("pmcid", ""),
    } for r in data["resultList"]["result"]]


SOURCES = {"arXiv": search_arxiv, "Europe PMC": search_europe_pmc}


def dedupe(papers: list[Paper]) -> list[Paper]:
    """Drop repeats by id or title, keeping the copy whose full text can be read."""
    out, seen = [], {}
    for paper in papers:
        paper = {**paper, "title": clean_text(paper["title"]), "abstract": clean_text(paper["abstract"]),
                 "url": safe_url(paper["url"])}
        if not paper["title"] or not paper["abstract"] or not paper["url"]:
            continue
        title = normalize_title(paper["title"])
        at = seen.get(paper["id"], seen.get(title))
        if at is None:
            seen[paper["id"]] = seen[title] = len(out)
            out.append(paper)
        elif not _readable(out[at]) and _readable(paper):
            out[at] = paper
    return out


def _readable(paper: Paper) -> bool:
    return bool(paper.get("arxiv_id") or paper.get("pmcid"))


_cache = Cache(300)  # recent answers, to respect the services' limits


def _search_one(source: str, query: str) -> list[Paper] | None:
    """One query on one source, or None if the source failed."""
    try:
        return _cache.get((source, query.lower()), lambda: SOURCES[source](query))
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        return None


def wait_for_most(futures: list) -> None:
    """Wait for every search, but once three in four are back, give the rest only a moment more."""
    deadline = time.monotonic() + SEARCH_SECONDS
    pending = set(futures)
    while pending and (left := deadline - time.monotonic()) > 0:
        _, pending = wait(pending, timeout=left, return_when=FIRST_COMPLETED)
        if len(pending) <= len(futures) / 4:
            wait(pending, timeout=min(1.5, max(0, deadline - time.monotonic())))
            return


@traceable(run_type="retriever")
def search_papers(queries: list[str]) -> tuple[list[Paper], list[str]]:
    """Run every query on every source. Returns the papers and the names of sources that failed or were too slow."""
    jobs = [(source, query) for source in SOURCES for query in queries]
    pool = ContextThreadPoolExecutor(max_workers=len(jobs))
    futures = [pool.submit(_search_one, *job) for job in jobs]
    wait_for_most(futures)
    pool.shutdown(wait=False)
    results = [f.result() if f.done() else None for f in futures]
    answered = {source for (source, _), result in zip(jobs, results) if result is not None}
    return dedupe([p for r in results for p in r or []]), [s for s in SOURCES if s not in answered]


# ---------- Full text ----------

SKIP = re.compile(r"^[\dA-Z.\s]*(?:references|bibliography|acknowledge?ments?|contents|author contributions?|"
                  r"competing interests|funding)\b", re.I)
TEX = {"sim": "~", "approx": "≈", "times": "×", "pm": "±", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠",
       "to": "→", "rightarrow": "→", "cdot": "·", "in": "∈", "infty": "∞", "alpha": "α", "beta": "β", "gamma": "γ",
       "delta": "δ", "epsilon": "ε", "lambda": "λ", "mu": "μ", "pi": "π", "sigma": "σ", "tau": "τ", "theta": "θ",
       "log": "log", "max": "max", "min": "min", "sum": "∑"}


def plain_tex(tex: str) -> str:
    """Readable text for simple inline LaTeX."""
    tex = re.sub(r"\\(?:math\w+|text\w*|operatorname|bm|boldsymbol)\s*\{([^{}]*)\}", r"\1", tex)
    tex = re.sub(r"\\([A-Za-z]+)", lambda m: TEX.get(m[1], ""), tex)
    tex = re.sub(r"\\([%&$#_{}])", r"\1", tex)
    return squash(re.sub(r"\\[,;:! ]", " ", tex).replace("{", "").replace("}", ""))


# Ways a page can hold text that readers do not see, which some papers use to plant instructions for an AI.
HIDDEN = re.compile(r"display:none|visibility:hidden|opacity:0(?:\.0+)?(?:;|$)|font-size:0(?:\.\d+)?(?:px|pt|em|%)?(?:;|$)"
                    r"|(?<![-\w])color:(?:white|#fff(?:fff)?\b|rgb\(255,255,255\))"
                    r"|--ltx-fg-color:(?:white|#fff(?:fff)?\b)", re.I)


def remove_hidden(soup: BeautifulSoup) -> None:
    for node in soup.find_all(lambda t: t.has_attr("hidden") or HIDDEN.search(re.sub(r"\s", "", t.get("style") or ""))):
        node.extract()


def parse_arxiv(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    remove_hidden(soup)
    for math in soup.find_all("math"):
        math.replace_with(plain_tex(math.get("alttext") or math.get_text()))
    for node in soup.select(".ltx_bibliography, .ltx_authors, .ltx_note, .ltx_equation, .ltx_equationgroup, "
                            ".ltx_float, figure table, nav, script, style"):
        node.extract()
    sections: dict[str, list[str]] = {}
    for p in soup.select(".ltx_abstract p, section p.ltx_p, figcaption"):
        host = p.find_parent(lambda t: t.name == "section" or "ltx_abstract" in (t.get("class") or []))
        if host is None:
            continue
        title = host.find(["h2", "h3", "h4", "h5"])
        heading = "Abstract" if host.name != "section" else squash(title.get_text()) if title else "Body"
        text = squash(p.get_text())
        if len(text) >= 40 and not SKIP.match(heading):
            sections.setdefault(heading, []).append(text)
    return [{"heading": h, "paragraphs": ps} for h, ps in sections.items()]


def parse_jats(xml: str) -> list[dict]:
    """JATS is the XML format biomedical archives use."""
    sections = []
    for sec in BeautifulSoup(xml, "lxml-xml").select("body sec"):
        title = sec.find("title", recursive=False)
        heading = squash(title.get_text()) if title else "Body"
        paragraphs = [t for p in sec.find_all("p", recursive=False) if len(t := squash(p.get_text())) > 40]
        if paragraphs and not SKIP.match(heading):
            sections.append({"heading": heading, "paragraphs": paragraphs})
    return sections


_ncbi_lock = threading.Lock()
_ncbi_next = 0.0


def _ncbi_turn() -> None:
    """NCBI allows three requests a second without a key, so calls are spaced out."""
    global _ncbi_next
    with _ncbi_lock:
        wait = _ncbi_next - time.monotonic()
        _ncbi_next = max(_ncbi_next, time.monotonic()) + 0.4
    if wait > 0:
        time.sleep(wait)


def fetch_pmc(pmcid: str) -> list[dict]:
    """Two archives hold the same papers and either can be slow, so the first readable copy wins."""
    def europe():
        return parse_jats(_get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML", timeout=25).text)

    def ncbi():
        _ncbi_turn()
        return parse_jats(_get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", timeout=25,
                               db="pmc", id=pmcid.removeprefix("PMC")).text)

    pool = ContextThreadPoolExecutor(max_workers=2)
    try:
        for done in as_completed([pool.submit(europe), pool.submit(ncbi)]):
            if not done.exception() and done.result():
                return done.result()
        return []
    finally:
        pool.shutdown(wait=False)


ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?")


@traceable(run_type="tool")
def fetch_sections(paper: Paper) -> tuple[list[dict], bool]:
    """Full text as headed sections, or just the abstract when there is no readable copy."""
    sections = []
    try:
        if ARXIV_ID.fullmatch(paper.get("arxiv_id") or ""):
            sections = parse_arxiv(_get(f"https://arxiv.org/html/{paper['arxiv_id']}", timeout=25).text)
        elif re.fullmatch(r"PMC\d+", paper.get("pmcid") or ""):
            sections = fetch_pmc(paper["pmcid"])
    except httpx.HTTPError:
        pass
    sections = [{"heading": clean_text(s["heading"]), "paragraphs": [clean_text(p) for p in s["paragraphs"]]} for s in sections]
    if len(sections) > 1:
        return sections, True
    return [{"heading": "Abstract", "paragraphs": [paper["abstract"]]}], False
