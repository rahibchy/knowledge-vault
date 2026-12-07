"""Optional web lookup. Off unless a project allows it, and nothing is sent until the user approves the query.

Only the search query leaves the machine, never document text. Search providers are pluggable:
  wikipedia   the default: no account or key, an open API that welcomes automated use
  brave       the whole web through the Brave Search API (KV_BRAVE_API_KEY; it has a free tier)
  searxng     your own SearXNG server (KV_SEARXNG_URL), the most private option
"""

import json
import os
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Protocol

USER_AGENT = "KnowledgeVault/3.0 (personal document assistant)"
TIMEOUT = 8
MAX_PAGE_BYTES = 2_000_000


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


@dataclass
class WebPage:
    title: str
    url: str
    html: bytes


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, limit: int) -> list[SearchResult]: ...


_REFERENCE = re.compile(r"\s*\[\s*(?:\d{1,3}|[a-z]|note \d+|citation needed|nb \d+)\s*\]", re.I)


def clean_text(text: str) -> str:
    """Drop reference markers like "[ 79 ]" or "[citation needed]": the model would take them for citations."""
    return _REFERENCE.sub("", text)


SUMMARY_CHARS = 1500


def summary(snippet: str, limit: int = SUMMARY_CHARS) -> str:
    """A search result's summary as one passage, cut at the end of a sentence."""
    text = "\n".join(p.strip() for p in clean_text(snippet).split("\n") if p.strip())
    if len(text) <= limit:
        return text
    cut = max(text.rfind(". ", 0, limit), text.rfind(".\n", 0, limit))
    return text[: cut + 1] if cut > 0 else text[:limit]


def sentences(text: str) -> set[str]:
    """Sentences with spacing normalised, to spot a page passage that repeats the summary."""
    found = set()
    for line in text.split("\n"):  # a heading on its own line isn't part of the next sentence
        line = re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"\s+", " ", line))
        found |= {s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", line) if len(s.strip()) > 30}
    return found


def _get(url: str, data: bytes | None = None, limit: int = MAX_PAGE_BYTES,
         headers: dict | None = None) -> tuple[bytes, str]:
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"Not a web address: {url}")
    request = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return response.read(limit), response.headers.get_content_type() or ""


class Wikipedia:
    name = "Wikipedia"

    def __init__(self, language: str = "en"):
        self.base = f"https://{language}.wikipedia.org"

    def search(self, query: str, limit: int) -> list[SearchResult]:
        """Each result's snippet is the article's opening summary as plain text: the part that states the main
        facts ("Argentina won the final..."), which a page's own passages can bury under tables and lists."""
        params = {"action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": limit,
                  "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": "max", "format": "json"}
        body, _ = _get(f"{self.base}/w/api.php?" + urllib.parse.urlencode(params))
        pages = sorted(json.loads(body).get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
        return [SearchResult(p["title"], f"{self.base}/wiki/" + urllib.parse.quote(p["title"].replace(" ", "_")),
                             p.get("extract", "").strip())
                for p in pages]


class Brave:
    name = "Brave Search"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def search(self, query: str, limit: int) -> list[SearchResult]:
        body, _ = _get("https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode(
            {"q": query, "count": limit}), headers={"Accept": "application/json", "X-Subscription-Token": self.api_key})
        return [SearchResult(r.get("title", ""), r["url"], re.sub(r"<[^>]+>", "", r.get("description", "")))
                for r in json.loads(body).get("web", {}).get("results", [])[:limit] if r.get("url")]


class SearXNG:
    name = "SearXNG"

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def search(self, query: str, limit: int) -> list[SearchResult]:
        body, _ = _get(f"{self.base_url}/search?" + urllib.parse.urlencode({"q": query, "format": "json"}))
        return [SearchResult(r.get("title", ""), r["url"], r.get("content", ""))
                for r in json.loads(body).get("results", [])[:limit] if r.get("url")]


def default_provider() -> SearchProvider:
    if os.getenv("KV_SEARXNG_URL"):
        return SearXNG(os.environ["KV_SEARXNG_URL"])
    if os.getenv("KV_BRAVE_API_KEY"):
        return Brave(os.environ["KV_BRAVE_API_KEY"])
    return Wikipedia()


def fetch(result: SearchResult) -> WebPage | None:
    """The page's HTML, or None if it can't be read (timeouts, PDFs, blocked sites). Never raises."""
    try:
        body, content_type = _get(result.url)
    except Exception:
        return None
    if "html" not in content_type and not body.lstrip()[:15].lower().startswith((b"<!doctype", b"<html")):
        return None
    return WebPage(result.title or result.url, result.url, body)


def domain(url: str) -> str:
    return re.sub(r"^www\.", "", urllib.parse.urlparse(url).netloc)


def suggest_query(question: str) -> str:
    """The question as a search query, without personal pronouns, ready for the user to edit before sending."""
    query = re.sub(r"\b(my|our|mine|i|me|we|us)\b", " ", question, flags=re.I)
    return " ".join(query.split()).rstrip("?").strip()
