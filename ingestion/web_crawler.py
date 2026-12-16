from __future__ import annotations

import ipaddress
from collections import deque
from typing import Any
from urllib.parse import urldefrag, urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup

from config import settings
from ingestion.text_processing import clean_text

HEADERS = {"User-Agent": "AgenticRAGDemo/1.0 (+https://streamlit.io)"}
TIMEOUT = (5, 15)
MAX_PAGE_BYTES = 3_000_000


def normalize_url(url: str) -> str:
    url, _ = urldefrag(url.strip())
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Only absolute HTTP/HTTPS URLs are supported: {url}")
    # Remove common tracking fragments from the query string is intentionally avoided;
    # query parameters can be semantically meaningful for documentation pages.
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path or "/", "", parsed.query, ""))


def _is_public_host(hostname: str) -> bool:
    host = hostname.lower().strip(".")
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".local", ".internal")):
        return False
    try:
        address = ipaddress.ip_address(host)
        return address.is_global
    except ValueError:
        # Reject obvious local hostnames. DNS resolution is not performed here to avoid
        # blocking the UI; this is a demo crawler, not a hardened general-purpose proxy.
        return "." in host


def _extract_page(url: str) -> dict[str, Any] | None:
    normalized = normalize_url(url)
    parsed = urlparse(normalized)
    if not _is_public_host(parsed.hostname or ""):
        raise ValueError("Local/private network URLs are not allowed.")

    response = requests.get(normalized, headers=HEADERS, timeout=TIMEOUT, allow_redirects=True)
    response.raise_for_status()
    final_url = normalize_url(response.url)
    final_host = urlparse(final_url).hostname or ""
    if not _is_public_host(final_host):
        raise ValueError("The URL redirected to a local/private host and was blocked.")
    content_type = response.headers.get("content-type", "").lower()
    if content_type and "html" not in content_type and "text/plain" not in content_type:
        return None
    if len(response.content) > MAX_PAGE_BYTES:
        raise ValueError("Page exceeds the 3 MB extraction limit.")

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "form"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    title = soup.title.get_text(" ", strip=True) if soup.title else final_url
    text = clean_text(main.get_text(" ", strip=True))
    if len(text) < 80:
        return None
    links = [urljoin(final_url, anchor["href"]) for anchor in soup.find_all("a", href=True)]
    return {"url": final_url, "title": title[:250], "content": text, "links": links}


def fetch_urls(urls: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    pages: list[dict[str, Any]] = []
    errors: list[str] = []
    seen: set[str] = set()
    for url in urls:
        try:
            normalized = normalize_url(url)
            if normalized in seen:
                continue
            seen.add(normalized)
            page = _extract_page(normalized)
            if page:
                pages.append(page)
        except Exception as exc:  # surface per-URL errors without failing the whole batch
            errors.append(f"{url}: {exc}")
    return pages, errors


def crawl_site(start_url: str, max_pages: int | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    """Bounded same-host breadth-first crawl. Never follows external domains."""
    max_pages = max_pages or settings.max_crawl_pages
    start = normalize_url(start_url)
    start_host = urlparse(start).netloc
    queue = deque([start])
    visited: set[str] = set()
    pages: list[dict[str, Any]] = []
    errors: list[str] = []

    while queue and len(visited) < max_pages:
        current = queue.popleft()
        if current in visited:
            continue
        visited.add(current)
        try:
            page = _extract_page(current)
            if not page:
                continue
            if urlparse(page["url"]).netloc != start_host:
                errors.append(f"{current}: redirect left the starting domain; page skipped.")
                continue
            pages.append(page)
            for candidate in page.get("links", []):
                try:
                    candidate = normalize_url(candidate)
                except ValueError:
                    continue
                parsed = urlparse(candidate)
                if parsed.netloc == start_host and candidate not in visited and candidate not in queue:
                    queue.append(candidate)
        except Exception as exc:
            errors.append(f"{current}: {exc}")
    return pages, errors
