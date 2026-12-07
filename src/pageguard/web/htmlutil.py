"""Static HTML helpers (no rendering): registrable domain, title/text, links, English check."""

from __future__ import annotations

import re
from urllib.parse import urljoin, urlsplit

import lxml.html
import tldextract
from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0

# bundled Public Suffix List snapshot (no network, reproducible); private suffixes such as
# github.io count, so user.github.io is its own registrable domain
_extract = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)

_STOPWORDS = frozenset(
    "the and of to a in is for that with on it as are this be by you at from or your have was "
    "an we not can will".split()
)
_WORD = re.compile(r"[a-z']+")
_TEXT_XPATH = (
    "//body//text()[not(ancestor::script) and not(ancestor::style) and not(ancestor::noscript)"
    " and not(ancestor::template)]"
)


def etld1(url_or_host: str) -> str:
    """Registrable domain (eTLD+1), lower-case; the host itself if it has no public suffix."""
    host = urlsplit(url_or_host).hostname if "//" in url_or_host else url_or_host
    ext = _extract(host or "")
    return (ext.top_domain_under_public_suffix or ext.domain or host or "").lower()


def parse(html: str) -> lxml.html.HtmlElement | None:
    try:
        return lxml.html.document_fromstring(html)
    except (ValueError, lxml.etree.ParserError):
        return None


def title_and_text(doc: lxml.html.HtmlElement) -> tuple[str, str]:
    title = " ".join((doc.findtext(".//title") or "").split())
    text = " ".join(" ".join(doc.xpath(_TEXT_XPATH)).split())
    return title, text


def links(doc: lxml.html.HtmlElement, base_url: str) -> list[str]:
    out = []
    for href in doc.xpath("//a/@href"):
        url = urljoin(base_url, href.strip()).split("#", 1)[0]
        if url.startswith(("http://", "https://")):
            out.append(url)
    return out


def english_score(text: str) -> float:
    """Share of English stopwords among words, times the share of ASCII letters (0..~0.5)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    ascii_frac = sum(c.isascii() for c in letters) / len(letters)
    words = _WORD.findall(text.lower())
    if not words:
        return 0.0
    return ascii_frac * sum(w in _STOPWORDS for w in words) / len(words)


def is_english(text: str, min_score: float) -> bool:
    """Cheap stopword filter first, then langdetect on the survivors."""
    if english_score(text[:5000]) < min_score:
        return False
    try:
        return detect(text[:2000]) == "en"
    except LangDetectException:
        return False
