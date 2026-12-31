"""Website ingestion through the Firecrawl v2 REST API.

Firecrawl does the fetching and HTML-to-Markdown conversion on its own servers. This
module validates the URL first (no private or internal targets), starts a bounded
crawl, polls it, and returns the same ``ParsedDocument`` that file uploads produce, so
chunking, embedding, retrieval and citations are shared.

Limitation: the DNS check happens here while the fetch happens at Firecrawl, so it
cannot defend against DNS rebinding. If you ever replace Firecrawl with a local
fetcher, the address must be re-checked at connection time.
"""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import re
import socket
import time
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

import requests

from ..errors import ExtractionError, WebIngestionError
from ..models import Page, ParsedDocument
from ..security import clean_text

logger = logging.getLogger(__name__)

_BLOCKED_SUFFIXES = (".local", ".localhost", ".internal", ".lan", ".home.arpa")
_MAX_PAGE_CHARS = 200_000
_TRANSIENT = {429, 502, 503, 504}
_sleep = time.sleep  # patched in tests
Progress = Callable[[str], None]


def _resolve(host: str) -> list[str]:
    return [info[4][0] for info in socket.getaddrinfo(host, None)]


def validate_url(url: str, resolver: Callable[[str], list[str]] = _resolve) -> str:
    """Return the normalised URL, or raise :class:`WebIngestionError`."""
    url = (url or "").strip()
    if not url:
        raise WebIngestionError("Please enter a website URL.")
    if len(url) > 2000 or re.search(r"[\s\x00-\x1f\\]", url):
        raise WebIngestionError("That URL is too long or contains invalid characters.")
    if "://" not in url:
        url = "https://" + url
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise WebIngestionError("That is not a valid URL.") from exc
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower().rstrip(".")
    if scheme not in ("http", "https"):
        raise WebIngestionError("Only http:// and https:// URLs are supported.")
    if parts.username or parts.password:
        raise WebIngestionError("URLs containing a username or password are not allowed.")
    if port not in (None, 80, 443):
        raise WebIngestionError("Only the standard web ports (80 and 443) are allowed.")
    if not host or host == "localhost" or host.endswith(_BLOCKED_SUFFIXES):
        raise WebIngestionError("Local and internal addresses are not allowed.")
    try:
        addresses = [str(ipaddress.ip_address(host))]
    except ValueError:
        if "." not in host:
            raise WebIngestionError("Please enter a full public domain name.") from None
        try:
            addresses = resolver(host)
        except (OSError, UnicodeError) as exc:
            raise WebIngestionError(f"The domain '{host}' could not be resolved.") from exc
    if not addresses or not all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses):
        raise WebIngestionError("Local and internal addresses are not allowed.")
    netloc = f"[{host}]" if ":" in host else host
    return urlunsplit((scheme, netloc, parts.path or "/", parts.query, ""))


class FirecrawlClient:
    def __init__(self, api_key: str, base_url: str = "https://api.firecrawl.dev", timeout: int = 180,
                 session: Any | None = None, poll_seconds: float = 2.0):
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.poll_seconds = poll_seconds
        self._http = session or requests.Session()

    def _request(self, method: str, url: str, **kwargs: Any) -> dict:
        for attempt in range(3):
            try:
                response = self._http.request(
                    method, url, headers={"Authorization": f"Bearer {self._key}"},
                    timeout=(10, 30), allow_redirects=False, **kwargs,
                )
            except requests.RequestException as exc:
                # a POST that timed out may have started a paid job: do not repeat it
                if method == "GET" and attempt < 2:
                    _sleep(2**attempt)
                    continue
                logger.warning("Firecrawl request failed: %s", type(exc).__name__)
                raise WebIngestionError("Could not reach Firecrawl. Check your connection and try again.") from exc
            status = response.status_code
            if status in _TRANSIENT and attempt < 2 and (method == "GET" or status == 429):
                _sleep(2 ** (attempt + 1))
                continue
            if status in (401, 403):
                raise WebIngestionError("The Firecrawl API key was rejected.")
            if status == 402:
                raise WebIngestionError("Your Firecrawl account is out of credits.")
            if status == 429:
                raise WebIngestionError("Firecrawl is rate-limiting requests. Please wait and try again.")
            if status >= 300:
                raise WebIngestionError(f"Firecrawl returned an error (HTTP {status}).")
            try:
                body = response.json()
            except ValueError as exc:
                raise WebIngestionError("Firecrawl returned an unreadable response.") from exc
            if body.get("success") is False:
                raise WebIngestionError("Firecrawl could not process that website.")
            return body
        raise WebIngestionError("Firecrawl is unavailable. Please try again later.")

    def crawl(self, url: str, max_pages: int, max_depth: int, progress: Progress | None = None) -> list[dict]:
        """Start a crawl and return the raw page objects (``markdown`` + ``metadata``)."""
        job = self._request("POST", f"{self.base_url}/v2/crawl", json={
            "url": url,
            "limit": max_pages,
            "maxDiscoveryDepth": max_depth,
            "allowExternalLinks": False,
            "scrapeOptions": {"formats": ["markdown"], "onlyMainContent": True},
        })
        job_id = str(job.get("id", ""))
        if not re.fullmatch(r"[\w-]{1,100}", job_id):
            raise WebIngestionError("Firecrawl did not return a crawl job.")
        status_url = f"{self.base_url}/v2/crawl/{job_id}"
        deadline = time.monotonic() + self.timeout
        while True:
            body = self._request("GET", status_url)
            state = body.get("status")
            if state == "completed":
                break
            if state in ("failed", "cancelled"):
                raise WebIngestionError(f"The crawl {state}. The site may block scraping.")
            if time.monotonic() > deadline:
                self._cancel(status_url)
                raise WebIngestionError("The crawl took too long. Try fewer pages or a smaller depth.")
            if progress:
                progress(f"Crawling: {body.get('completed', 0)} of {body.get('total', '?')} pages")
            _sleep(self.poll_seconds)
        pages = list(body.get("data") or [])
        next_url = body.get("next")
        # follow pagination only on the configured host, so the key is never sent elsewhere
        while next_url and len(pages) < max_pages and urlsplit(next_url).netloc == urlsplit(self.base_url).netloc:
            body = self._request("GET", next_url)
            if not body.get("data"):
                break
            pages.extend(body["data"])
            next_url = body.get("next")
        return pages[:max_pages]

    def _cancel(self, status_url: str) -> None:
        try:
            self._request("DELETE", status_url)
        except WebIngestionError:
            logger.warning("Could not cancel a timed-out crawl")


def clean_markdown(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # images
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links -> their text
    text = re.sub(r"(?im)^\s*(skip to (main )?content|accept( all)? cookies)\s*$", "", text)
    return clean_text(text)


def _meta(value: Any) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value or "").strip()


def load_website(url: str, client: FirecrawlClient, max_pages: int = 10, max_depth: int = 2,
                 progress: Progress | None = None) -> ParsedDocument:
    """Crawl ``url`` (already validated) into one document with one ``Page`` per web page."""
    raw = client.crawl(url, max_pages, max_depth, progress)
    pages: list[Page] = []
    seen: set[str] = set()
    skipped = 0
    for item in raw:
        meta = item.get("metadata") or {}
        source = _meta(meta.get("sourceURL") or meta.get("url")) or url
        status = meta.get("statusCode")
        text = clean_markdown(str(item.get("markdown") or "")[:_MAX_PAGE_CHARS])
        digest = hashlib.sha256(text.encode()).hexdigest()
        if (isinstance(status, int) and status >= 400) or len(text) < 30 or digest in seen \
                or urlsplit(source).scheme not in ("http", "https"):
            skipped += 1
            continue
        seen.add(digest)
        title = clean_text(_meta(meta.get("title")))[:120] or urlsplit(source).path or source
        pages.append(Page(text=text, label=title, url=source))
    if not pages:
        raise ExtractionError("No readable text was found. The site may be blocked, empty or require a login.")
    parts = urlsplit(url)
    name = (parts.netloc + parts.path).rstrip("/")[:100]
    warnings = [f"{skipped} page(s) skipped (errors, empty or duplicate content)."] if skipped else []
    return ParsedDocument(
        name=name,
        doc_id="web-" + hashlib.sha256(url.encode()).hexdigest()[:16],
        kind="web",
        size_bytes=sum(len(p.text.encode()) for p in pages),
        pages=pages,
        warnings=warnings,
        url=url,
    )
