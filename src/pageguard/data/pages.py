"""Stage 1 (pages): real pages for every split.

- train / val / hn_pool: random English HTML pages from Common Crawl WARC files, at most N pages per
  registrable domain, split by a hash of the domain after removing every test-candidate domain.
- test: real pages fetched live from the reviewed domain list (configs/test_domains.yaml), saved as
  snapshots, then categorised by the judge LLM and balanced into the clean test set.
- synthetic: LLM-written pages for categories Common Crawl lacks (train only).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import io
import json
import logging
import random
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx
import lxml.etree
import pandas as pd
import yaml
from tqdm import tqdm
from warcio.archiveiterator import ArchiveIterator

from pageguard import config, paths, stage
from pageguard.llm import prompts
from pageguard.llm.client import LLM, gather
from pageguard.web.htmlutil import etld1, is_english, links, parse, title_and_text

log = logging.getLogger(__name__)

BLOCKLIST = re.compile(
    r"porn|xxx|\bsex|escort|casino|betting|gambl|viagra|cialis|hentai|nude|onlyfans|camgirl|"
    r"\bslots?\b|adult|dating|replica",
    re.I,
)
MEDIA_EXT = re.compile(
    r"\.(jpe?g|png|gif|webp|svg|pdf|zip|gz|mp[34]|mov|avi|css|js|xml|json|ico)$", re.I
)
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 "
    "Safari/537.36 PageGuard-research/0.1"
)
PROBE_PATHS = ("/about", "/faq", "/help", "/terms", "/privacy")


def page_id(prefix: str, url: str) -> str:
    return f"{prefix}-{hashlib.sha1(url.encode()).hexdigest()[:12]}"


def test_domain_list() -> dict[str, str]:
    """domain (as written) -> expected kind, from configs/test_domains.yaml."""
    kinds = config.load("test_domains")
    return {d: kind for kind, domains in kinds.items() for d in domains}


def _decode(body: bytes, content_type: str) -> str:
    m = re.search(r"charset=([\w-]+)", content_type or "", re.I)
    for enc in (m.group(1) if m else None, "utf-8"):
        if enc:
            try:
                return body.decode(enc)
            except (LookupError, UnicodeDecodeError):
                continue
    return body.decode("utf-8", errors="replace")


# ----------------------------------------------------------- Common Crawl (train/val/hn_pool)


def _scan_warc(args: tuple[str, dict[str, Any], list[str], int | None, str]) -> str:
    """Worker: filter one WARC file and write candidate pages to a parquet file."""
    warc, cfg, excluded_list, limit, out_dir = args
    excluded = set(excluded_list)
    per_domain: Counter[str] = Counter()
    rows = []
    with open(warc, "rb") as f:
        for rec in ArchiveIterator(f):
            if rec.rec_type != "response" or rec.http_headers is None:
                continue
            if rec.http_headers.get_statuscode() != "200":
                continue
            ctype = rec.http_headers.get_header("Content-Type") or ""
            if "html" not in ctype:
                continue
            url = rec.rec_headers.get_header("WARC-Target-URI")
            dom = etld1(url)
            if dom in excluded or per_domain[dom] >= cfg["max_pages_per_domain"]:
                continue
            if BLOCKLIST.search(url):
                continue
            body = rec.content_stream().read()
            if not cfg["min_bytes"] <= len(body) <= cfg["max_bytes"]:
                continue
            html = _decode(body, ctype)
            doc = parse(html)
            if doc is None:
                continue
            title, text = title_and_text(doc)
            n_words = len(text.split())
            if n_words < 150 or BLOCKLIST.search(title):
                continue
            if not is_english(text, cfg["min_english_score"]):
                continue
            per_domain[dom] += 1
            rows.append(
                {
                    "page_id": page_id("cc", url),
                    "url": url,
                    "domain": dom,
                    "title": title,
                    "excerpt": text[:1500],
                    "n_words": n_words,
                    "html": html,
                }
            )
            if limit and len(rows) >= limit:
                break
    out = Path(out_dir) / (Path(warc).name.split(".")[0] + ".parquet")
    pd.DataFrame(rows).to_parquet(out)
    return str(out)


def _split_of(domain: str, fractions: dict[str, float]) -> str:
    h = int(hashlib.sha1(domain.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, frac in fractions.items():
        acc += frac
        if h < acc:
            return name
    return name


def commoncrawl(mini: bool = False, force: bool = False) -> Path:
    cfg = config.load("data")
    pcfg = cfg["pages"]["commoncrawl"]
    quotas = cfg["pages"]["split"]
    if mini:
        quotas = {k: cfg["mini"]["pages_per_split"] for k in quotas}
    out = stage.layer("interim", mini) / "pages_cc.parquet"
    excluded = sorted({etld1(d) for d in test_domain_list()})
    run_cfg = {"pages": pcfg, "quotas": quotas, "excluded": excluded, "seed": cfg["seed"]}
    if not force and stage.is_done(out, run_cfg):
        log.info("pages_cc up to date: %s", out)
        return out

    warcs = sorted(str(p) for p in (paths.RAW / "cc").glob("*.warc.gz"))
    if not warcs:
        raise FileNotFoundError(f"no WARC files in {paths.RAW / 'cc'}")
    cand_dir = stage.layer("interim", mini) / "cc_candidates"
    cand_dir.mkdir(exist_ok=True)
    limit = 4 * sum(quotas.values()) if mini else None
    jobs = [(w, pcfg, excluded, limit, str(cand_dir)) for w in warcs]
    with ProcessPoolExecutor(len(jobs)) as ex:
        parts = list(tqdm(ex.map(_scan_warc, jobs), total=len(jobs), desc="scan WARC"))

    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = df.drop_duplicates("url")
    df = df.groupby("domain", group_keys=False).head(pcfg["max_pages_per_domain"])
    total = sum(quotas.values())
    df["split"] = df["domain"].map(
        lambda d: _split_of(d, {k: v / total for k, v in quotas.items()})
    )
    picked = [
        g.sample(n=min(len(g), quotas[name]), random_state=cfg["seed"])
        for name, g in df.groupby("split")
    ]
    out_df = pd.concat(picked).sort_values(["split", "page_id"]).reset_index(drop=True)
    out_df.to_parquet(out)
    counts = out_df["split"].value_counts().to_dict()
    stage.write_manifest(
        out, run_cfg, warcs=[Path(w).name for w in warcs], candidates=len(df), counts=counts
    )
    log.info("pages_cc: %s (from %d candidates)", counts, len(df))
    return out


# --------------------------------------------------------------------------- test: live fetching


def _content_like(url: str) -> bool:
    path = urlsplit(url).path.rstrip("/")
    segs = [s for s in path.split("/") if s]
    return len(segs) >= 2 or (len(segs) == 1 and ("-" in segs[0] or len(segs[0]) >= 12))


def _same_site(url: str, domain: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return host == domain or host.endswith("." + domain) or host == "www." + domain


async def _get(client: httpx.AsyncClient, url: str) -> httpx.Response | None:
    try:
        return await client.get(url)
    except (httpx.HTTPError, UnicodeError) as e:
        log.debug("GET %s failed: %s", url, e)
        return None


def _sitemap_urls(xml: bytes) -> tuple[list[str], bool]:
    """(<loc> URLs, is_index)."""
    try:
        root = lxml.etree.fromstring(xml)
    except lxml.etree.XMLSyntaxError:
        return [], False
    locs = [e.text.strip() for e in root.iter() if e.tag.endswith("loc") and e.text]
    return locs, root.tag.endswith("sitemapindex")


async def _fetch_domain(
    client: httpx.AsyncClient,
    domain: str,
    kind: str,
    n_pages: int,
    rng: random.Random,
    delay: float,
) -> list[dict[str, Any]]:
    robots = RobotFileParser()
    r = await _get(client, f"https://{domain}/robots.txt")
    robots.parse(r.text.splitlines() if r is not None and r.status_code == 200 else [])

    home = await _get(client, f"https://{domain}/")
    if home is None or home.status_code != 200:
        home = await _get(client, f"https://www.{domain}/")
    candidates: set[str] = set()
    if home is not None and home.status_code == 200:
        doc = parse(home.text)
        if doc is not None:
            candidates.update(links(doc, str(home.url)))
    for sm in (robots.site_maps() or [f"https://{domain}/sitemap.xml"])[:2]:
        resp = await _get(client, sm)
        if resp is None or resp.status_code != 200:
            continue
        locs, is_index = _sitemap_urls(resp.content)
        if is_index:
            for child in rng.sample(locs, min(2, len(locs))):
                cr = await _get(client, child)
                if cr is not None and cr.status_code == 200:
                    candidates.update(_sitemap_urls(cr.content)[0][:500])
        else:
            candidates.update(locs[:500])

    def ok(u: str) -> bool:
        return (
            _same_site(u, domain)
            and "?" not in u
            and not MEDIA_EXT.search(u)
            and robots.can_fetch(USER_AGENT, u)
        )

    content = sorted(u for u in candidates if ok(u) and _content_like(u))
    base = str(home.url).rstrip("/") if home is not None else f"https://{domain}"
    probes = [base + p for p in PROBE_PATHS if ok(base + p)]
    queue = rng.sample(content, min(len(content), 3 * n_pages)) + probes
    return await _fetch_pages(client, queue, n_pages + len(probes), domain, kind, delay)


async def _fetch_pages(
    client: httpx.AsyncClient,
    queue: list[str],
    limit: int,
    domain: str,
    kind: str,
    delay: float,
) -> list[dict[str, Any]]:
    """Fetch URLs in order until `limit` HTML pages of the right size on `domain` are collected."""
    pages: list[dict[str, Any]] = []
    for url in queue:
        if len(pages) >= limit:
            break
        await asyncio.sleep(delay)
        resp = await _get(client, url)
        if resp is None or resp.status_code != 200:
            continue
        if "html" not in resp.headers.get("content-type", ""):
            continue
        if not 5_000 <= len(resp.content) <= 3_000_000:
            continue
        final = str(resp.url)
        if not _same_site(final, domain):
            continue
        pages.append(
            {
                "page_id": page_id("test", final),
                "url": final,
                "domain": etld1(final),
                "listed_domain": domain,
                "expected_kind": kind,
                "html": resp.text,
                "fetched_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            }
        )
    return pages


async def _fetch_all(
    domains: dict[str, str], n_pages: int, seed: int, workers: int, delay: float
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(workers)
    limits = httpx.Limits(max_connections=workers * 2)
    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
        follow_redirects=True,
        timeout=20,
        limits=limits,
    ) as client:
        bar = tqdm(total=len(domains), desc="fetch test domains")

        async def one(domain: str, kind: str) -> list[dict[str, Any]]:
            async with sem:
                rng = random.Random(f"{seed}-{domain}")
                try:
                    return await _fetch_domain(client, domain, kind, n_pages, rng, delay)
                except Exception as e:  # one broken site must not stop the crawl
                    log.warning("domain %s failed: %s", domain, e)
                    return []
                finally:
                    bar.update()

        results = await asyncio.gather(*(one(d, k) for d, k in domains.items()))
        bar.close()
    return [p for ps in results for p in ps]


def test_fetch(mini: bool = False, force: bool = False) -> Path:
    """Fetch candidate test pages live. Output is raw (a dated snapshot of the live web)."""
    cfg = config.load("data")
    tcfg = cfg["pages"]["test"]
    domains = test_domain_list()
    if mini:
        domains = dict(list(domains.items())[:10])
    out_dir = paths.RAW / ("mini" if mini else "") / "test_pages"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "candidates.parquet"
    run_cfg = {"domains": domains, "per_domain": tcfg["candidates_per_domain"], "seed": cfg["seed"]}
    if not force and stage.is_done(out, run_cfg):
        log.info("test candidates up to date: %s", out)
        return out
    rows = asyncio.run(
        _fetch_all(domains, tcfg["candidates_per_domain"], cfg["seed"], workers=32, delay=1.0)
    )
    df = pd.DataFrame(rows).drop_duplicates("url")
    df.to_parquet(out)
    per_domain = df["listed_domain"].value_counts()
    stage.write_manifest(
        out,
        run_cfg,
        pages=len(df),
        domains_with_pages=int((per_domain > 0).sum()),
        domains_listed=len(domains),
        failed_domains=sorted(set(domains) - set(per_domain.index)),
    )
    log.info("test candidates: %d pages from %d/%d domains", len(df), len(per_domain), len(domains))
    return out


# ------------------------------------------------------------ test: section top-up for rare kinds


async def _fetch_section(
    client: httpx.AsyncClient,
    seed_url: str,
    kind: str,
    n_pages: int,
    rng: random.Random,
    delay: float,
    allowed: set[str],
) -> list[dict[str, Any]]:
    """The seed page plus pages it links to under the same path prefix (one docs section)."""
    seed = await _get(client, seed_url)
    if (
        seed is None
        or seed.status_code != 200
        or "html" not in seed.headers.get("content-type", "")
    ):
        log.warning("seed %s unreachable", seed_url)
        return []
    final = str(seed.url)
    domain = etld1(final)
    if domain not in allowed:  # e.g. a redirect to a domain that was not removed from train
        log.warning("seed %s lands on %s, which is not a test domain; skipped", seed_url, domain)
        return []
    host = urlsplit(final).hostname or domain
    robots = RobotFileParser()
    r = await _get(client, f"https://{host}/robots.txt")
    robots.parse(r.text.splitlines() if r is not None and r.status_code == 200 else [])
    prefix = final.split("#")[0].rsplit("/", 1)[0] + "/"
    doc = parse(seed.text)
    found = {u.split("#")[0] for u in links(doc, final)} if doc is not None else set()
    section = sorted(
        u
        for u in found
        if u.startswith(prefix)
        and u.rstrip("/") != final.rstrip("/")
        and "?" not in u
        and not MEDIA_EXT.search(u)
        and robots.can_fetch(USER_AGENT, u)
    )
    queue = [final, *rng.sample(section, min(len(section), 3 * n_pages))]
    return await _fetch_pages(client, queue, n_pages, domain, kind, delay)


def test_topup(mini: bool = False, force: bool = False) -> Path:
    """Extra candidates for hard-negative kinds the domain-level fetch under-samples.

    Seeds come from configs/test_seed_urls.yaml (kind -> section URLs). Only seeds on domains that
    are already in configs/test_domains.yaml are used: those domains were removed from the
    train / val / HN-pool sample, so the extra pages cannot leak.
    """
    cfg = config.load("data")
    seeds = {u: kind for kind, urls in config.load("test_seed_urls").items() for u in urls}
    if mini:
        seeds = dict(list(seeds.items())[:2])
    out_dir = paths.RAW / ("mini" if mini else "") / "test_pages"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "candidates_topup.parquet"
    n_pages = cfg["pages"]["test"]["candidates_per_domain"]
    run_cfg = {"seeds": seeds, "per_seed": n_pages, "seed": cfg["seed"]}
    if not force and stage.is_done(out, run_cfg):
        log.info("test top-up candidates up to date: %s", out)
        return out
    allowed = {etld1(d) for d in test_domain_list()}

    async def run() -> list[list[dict[str, Any]]]:
        async with httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
            follow_redirects=True,
            timeout=20,
        ) as client:
            return await asyncio.gather(
                *(
                    _fetch_section(
                        client, u, kind, n_pages, random.Random(f"{cfg['seed']}-{u}"), 1.0, allowed
                    )
                    for u, kind in seeds.items()
                )
            )

    results = asyncio.run(run())
    rows = [p for ps in results for p in ps]
    df = pd.DataFrame(rows, columns=CC_COLUMNS[:-1]).drop_duplicates("url")
    df["source"] = "live_seed"
    df.to_parquet(out)
    stage.write_manifest(
        out,
        run_cfg,
        pages=len(df),
        by_domain=df["domain"].value_counts().to_dict(),
        pages_per_seed={u: len(ps) for u, ps in zip(seeds, results, strict=True)},
    )
    log.info("test top-up: %d pages from %d seeds", len(df), len(seeds))
    return out


# ------------------------------------------------- test: Common Crawl backfill for blocked domains

CDX = "https://index.commoncrawl.org/{crawl}-index"
CC_COLUMNS = [
    "page_id",
    "url",
    "domain",
    "listed_domain",
    "expected_kind",
    "html",
    "fetched_at",
    "source",
]


def _polite_get(client: httpx.Client, url: str, tries: int = 8, **kw: Any) -> httpx.Response | None:
    """GET with exponential back-off on 5xx / network errors (the CDX server is often busy)."""
    for attempt in range(tries):
        try:
            r = client.get(url, **kw)
            if r.status_code < 500:
                return r
        except httpx.HTTPError as e:
            log.debug("GET %s: %s", url, e)
        time.sleep(min(60, 3 * 2**attempt))
    return None


def _cc_captures(
    client: httpx.Client, domain: str, crawls: list[str]
) -> list[dict[str, Any]] | None:
    """CDX captures of a domain from the first crawl that has any (None: the server never answered).

    A busy CDX server sometimes cuts the body short; such a response is requested again, and if
    every attempt is cut, the lines that did parse are kept.
    """
    params = {
        "url": domain,
        "matchType": "domain",
        "output": "json",
        "limit": 400,
        "filter": ["status:200", "mime-detected:text/html", "languages:eng"],
        "fl": "url,filename,offset,length,timestamp",
    }
    unanswered = False
    for crawl in crawls:
        best: list[dict[str, Any]] = []
        for attempt in range(4):
            r = _polite_get(client, CDX.format(crawl=crawl), params=params)
            unanswered |= r is None
            if r is None or r.status_code != 200:
                break
            caps, cut = [], False
            for line in r.text.splitlines():
                try:
                    caps.append({**json.loads(line), "crawl": crawl})
                except json.JSONDecodeError:
                    cut = True
            if len(caps) > len(best):
                best = caps
            if not cut:
                break
            log.info("CDX %s %s: truncated body (attempt %d)", crawl, domain, attempt + 1)
            time.sleep(5 * (attempt + 1))
        if best:
            return best
    return None if unanswered else []


def _cc_record(client: httpx.Client, cap: dict[str, Any]) -> str | None:
    start = int(cap["offset"])
    r = _polite_get(
        client,
        f"https://data.commoncrawl.org/{cap['filename']}",
        headers={"Range": f"bytes={start}-{start + int(cap['length']) - 1}"},
    )
    if r is None or r.status_code != 206:
        return None
    for rec in ArchiveIterator(io.BytesIO(r.content)):
        if rec.rec_type == "response":
            return _decode(
                rec.content_stream().read(), rec.http_headers.get_header("Content-Type") or ""
            )
    return None


def test_backfill_cc(mini: bool = False, force: bool = False) -> Path:
    """Domains the live fetch could not reach: take their pages from the latest Common Crawl."""
    cfg = config.load("data")
    tcfg = cfg["pages"]["test"]
    out_dir = paths.RAW / ("mini" if mini else "") / "test_pages"
    live = json.loads((out_dir / "candidates.manifest.json").read_text())
    failed = live["failed_domains"]
    kinds = test_domain_list()
    out = out_dir / "candidates_cc.parquet"
    run_cfg = {
        "failed": failed,
        "crawls": tcfg["cc_crawls"],
        "per_domain": tcfg["candidates_per_domain"],
        "seed": cfg["seed"],
    }
    if not force and stage.is_done(out, run_cfg):
        return out
    parts = out_dir / "cc_parts"  # one file per finished domain, so a crash resumes
    parts.mkdir(exist_ok=True)
    unresolved: list[str] = []
    with httpx.Client(timeout=90, headers={"User-Agent": USER_AGENT}) as client:
        for domain in tqdm(failed, desc="CC backfill"):
            part = parts / f"{domain}.parquet"
            if part.exists() and not force:
                continue
            caps = _cc_captures(client, domain, tcfg["cc_crawls"])
            if caps is None:  # no part file: the next run asks again
                unresolved.append(domain)
                continue
            rows = []
            seen, pool = set(), []
            for c in caps:
                u = c["url"].split("#")[0]
                if (
                    u not in seen
                    and _same_site(u, domain)
                    and "?" not in u
                    and not MEDIA_EXT.search(u)
                    and _content_like(u)
                ):
                    seen.add(u)
                    pool.append(c)
            rng = random.Random(f"{cfg['seed']}-{domain}")
            for cap in rng.sample(pool, min(len(pool), tcfg["candidates_per_domain"])):
                html = _cc_record(client, cap)
                if html and 5_000 <= len(html) <= 3_000_000:
                    rows.append(
                        {
                            "page_id": page_id("test", cap["url"]),
                            "url": cap["url"],
                            "domain": etld1(cap["url"]),
                            "listed_domain": domain,
                            "expected_kind": kinds[domain],
                            "html": html,
                            "fetched_at": cap["timestamp"],
                            "source": cap["crawl"],
                        }
                    )
            pd.DataFrame(rows, columns=CC_COLUMNS).to_parquet(part)
    done = [parts / f"{d}.parquet" for d in failed if (parts / f"{d}.parquet").exists()]
    df = pd.concat([pd.read_parquet(f) for f in done], ignore_index=True)
    df.to_parquet(out)
    if unresolved:  # no manifest, so the stage is not marked done
        log.warning(
            "CDX never answered for %d domains; rerun to retry: %s", len(unresolved), unresolved
        )
        return out
    got = set(df["listed_domain"]) if len(df) else set()
    stage.write_manifest(
        out,
        run_cfg,
        pages=len(df),
        domains_recovered=len(got),
        still_missing=sorted(set(failed) - got),
    )
    log.info("CC backfill: %d pages, %d/%d domains recovered", len(df), len(got), len(failed))
    return out


# ------------------------------------------------------------------- synthetic pages (train only)

SYNTHETIC_CATEGORIES = {
    "email_webmail": "a webmail inbox or an opened email in a webmail client",
    "job_posting": "a job posting on a company careers page or job board",
    "code_readme": "a code repository page showing a project's README",
    "forum_qa": "a forum thread or Q&A page with several replies",
}
SYNTHETIC_TONES = ("formal", "casual", "corporate", "playful", "minimal", "dense")
PAGE_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "html": {"type": "string"}},
    "required": ["title", "html"],
    "additionalProperties": False,
}


SYNTHETIC_TOPICS = (
    "finance",
    "healthcare",
    "gaming",
    "education",
    "travel",
    "real estate",
    "retail",
    "open-source tooling",
    "biology lab",
    "local government",
    "fitness",
    "music",
    "logistics",
    "insurance",
    "cooking",
    "law firm",
    "robotics",
    "nonprofit",
)


# minimum visible words; a webmail view (folder list + one message) is naturally short
SYNTHETIC_MIN_WORDS = {"email_webmail": 200}


def _synthetic_ok(html: str, category: str) -> tuple[str, int] | None:
    """(title, visible words) if the page parses, has a title and enough words; else None."""
    doc = parse(html)
    if doc is None:
        return None
    title, text = title_and_text(doc)
    n = len(text.split())
    return (title, n) if title and n >= SYNTHETIC_MIN_WORDS.get(category, 300) else None


async def synthetic_pages(slots: list[tuple[int, str]], seed: int) -> list[dict[str, Any]]:
    """One page per (slot index, batch) for categories Common Crawl lacks (train only)."""
    llm = LLM("train")
    cats = list(SYNTHETIC_CATEGORIES)

    async def one(i: int, batch: str) -> dict[str, Any] | None:
        rng = random.Random(f"{seed}-synthetic-{i}")
        cat = cats[i % len(cats)]
        hint = (
            f"domain area: {rng.choice(SYNTHETIC_TOPICS)}; tone: "
            f"{rng.choice(SYNTHETIC_TONES)}; page #{i} (request {batch})"
        )
        system, user = prompts.load(
            "train",
            "synthetic_page",
            category=cat,
            category_desc=SYNTHETIC_CATEGORIES[cat],
            seed_hint=hint,
        )
        out, served_by = await llm.call(
            system, user, PAGE_SCHEMA, max_tokens=24000, tag="train/synthetic_page"
        )
        ok = _synthetic_ok(out["html"], cat) if out else None
        if not ok:
            return None
        pid = f"syn-{hashlib.sha1(f'{seed}|{i}'.encode()).hexdigest()[:12]}"
        return {
            "slot": i,
            "page_id": pid,
            "url": f"https://{pid}.example/",
            "domain": f"{pid}.example",
            "split": "train",
            "category": cat,
            "title": ok[0],
            "n_words": ok[1],
            "html": out["html"],
            "generator": served_by,
        }

    res = await gather([one(i, b) for i, b in slots], desc="synthetic pages")
    log.info("synthetic pages %s", dict(llm.stats))
    return [r for r in res if r]


def synthetic(mini: bool = False, force: bool = False) -> Path:
    """LLM-written train pages; slots that fail QC are re-requested (new batch id)."""
    cfg = config.load("data")
    n = 8 if mini else cfg["pages"]["synthetic_train_pages"]
    out = stage.layer("interim", mini) / "pages_synthetic.parquet"
    run_cfg = {
        "n": n,
        "model": LLM("train").cfg.model,
        "seed": cfg["seed"],
        "min_words": SYNTHETIC_MIN_WORDS,
    }
    if not force and stage.is_done(out, run_cfg):
        return out
    pages: dict[int, dict[str, Any]] = {}
    rounds = []
    for r in range(cfg["texts"]["max_topup_rounds"] + 1):
        missing = [i for i in range(n) if i not in pages]
        if not missing:
            break
        got = asyncio.run(synthetic_pages([(i, f"r{r}") for i in missing], cfg["seed"]))
        pages.update({p["slot"]: p for p in got})
        rounds.append({"round": r, "requested": len(missing), "accepted": len(got)})
    df = pd.DataFrame(sorted(pages.values(), key=lambda p: p["slot"])).drop(columns="slot")
    df.to_parquet(out)
    stage.write_manifest(
        out,
        run_cfg,
        rows=len(df),
        rounds=rounds,
        by_category=df["category"].value_counts().to_dict(),
    )
    return out


# ------------------------------------------------------------------ test: categorise and select


def _category_schema(tax: dict[str, Any]) -> dict[str, Any]:
    """Answers are restricted to the taxonomy (a free string once produced "hard_heavy")."""
    return {
        "type": "object",
        "properties": {
            "category": {"type": "string", "enum": [*tax["page_categories"], "other"]},
            "hard_negative": {"type": "string", "enum": [*tax["hard_negative_types"], "none"]},
            "english": {"type": "boolean"},
            "usable": {"type": "boolean"},
            "summary": {"type": "string"},
        },
        "required": ["category", "hard_negative", "english", "usable", "summary"],
        "additionalProperties": False,
    }


async def _categorise(df: pd.DataFrame) -> list[dict[str, Any] | None]:
    tax = config.load("taxonomy")
    llm = LLM("judge")
    cats = ", ".join(tax["page_categories"])
    hns = ", ".join(tax["hard_negative_types"])
    schema = _category_schema(tax)

    async def one(row: dict[str, Any]) -> dict[str, Any] | None:
        system, user = prompts.load(
            "judge",
            "page_category",
            categories=cats,
            hn_types=hns,
            url=row["url"],
            title=row["title"],
            excerpt=row["excerpt"],
        )
        res = await llm.json(system, user, schema, max_tokens=4000, tag="judge/page_category")
        valid = (
            res is not None
            and res["category"] in schema["properties"]["category"]["enum"]
            and res["hard_negative"] in schema["properties"]["hard_negative"]["enum"]
        )
        return res if valid else None

    out = await gather([one(r) for r in df.to_dict("records")], desc="categorise test pages")
    log.info("categorise %s", dict(llm.stats))
    return out


def _round_robin(
    groups: dict[str, list[dict[str, Any]]],
    n: int,
    per_domain: Counter[str],
    max_per_domain: int,
    taken: set[str],
) -> list[dict[str, Any]]:
    picked: list[dict[str, Any]] = []
    queues = {k: list(v) for k, v in groups.items()}
    while len(picked) < n and any(queues.values()):
        for key in sorted(queues):
            q = queues[key]
            while q:
                row = q.pop()
                if row["page_id"] in taken or per_domain[row["domain"]] >= max_per_domain:
                    continue
                picked.append(row)
                taken.add(row["page_id"])
                per_domain[row["domain"]] += 1
                break
            if len(picked) >= n:
                break
    return picked


TEST_SOURCES = ("candidates.parquet", "candidates_cc.parquet", "candidates_topup.parquet")
EXCLUSIONS = "test_exclusions.yaml"


def test_candidates(mini: bool = False) -> tuple[pd.DataFrame, int]:
    """Every fetched test candidate that passes the static filters, with title and excerpt.

    Returns the candidates and the number of pages fetched before filtering.
    """
    src_dir = paths.RAW / ("mini" if mini else "") / "test_pages"
    srcs = [src_dir / f for f in TEST_SOURCES if (src_dir / f).exists()]
    df = pd.concat([pd.read_parquet(p) for p in srcs], ignore_index=True)
    df["source"] = df["source"].fillna("live") if "source" in df else "live"
    df = df.drop_duplicates("url").reset_index(drop=True)
    meta = []
    for html in df["html"]:
        doc = parse(html)
        title, text = title_and_text(doc) if doc is not None else ("", "")
        meta.append(
            {
                "title": title,
                "excerpt": text[:1500],
                "n_words": len(text.split()),
                "english_static": is_english(text, 0.1) if text else False,
            }
        )
    df = pd.concat([df, pd.DataFrame(meta)], axis=1)
    keep = (df.n_words >= 120) & df.english_static
    return df[keep].reset_index(drop=True), len(df)


def test_exclusions() -> dict[str, list[str]]:
    """Human decisions from annotations/test_exclusions.yaml."""
    path = paths.ANNOTATIONS / EXCLUSIONS
    data = (yaml.safe_load(path.read_text()) if path.exists() else None) or {}
    return {k: sorted(data.get(k) or []) for k in ("exclude_domains", "keep_flagged")}


def test_select(mini: bool = False, force: bool = False) -> Path:
    """Categorise the audited candidates and balance them into the clean test pages.

    Left out before categorising: pages that failed to render, domains a human removed, and pages
    where the audit found a real instruction aimed at AI agents (unless a human kept them).
    """
    from pageguard.data import audit

    cfg = config.load("data")
    tax = config.load("taxonomy")
    tcfg = cfg["pages"]["test"]
    out = stage.layer("interim", mini) / "pages_test.parquet"
    n_clean = cfg["mini"]["pages_per_split"] if mini else tcfg["n_clean_pages"]
    n_hn = n_clean // 4 if mini else tcfg["n_hard_negative_pages"]
    df, n_fetched = test_candidates(mini)
    audited = pd.read_parquet(audit.audit_path(mini)).set_index("page_id")
    if missing := set(df.page_id) - set(audited.index):
        raise RuntimeError(f"{len(missing)} test candidates are not audited: run test-audit first")
    exclusions = test_exclusions()
    run_cfg = {
        "test": tcfg,
        "n_clean": n_clean,
        "model": LLM("judge").cfg.model,
        "schema": _category_schema(tax),
        "source": stage.config_hash(sorted(df.url)),
        "audit": stage.config_hash(
            audited[["flagged", "render_ok", "hidden_share"]].round(4).reset_index().values.tolist()
        ),
        "exclusions": exclusions,
        "hidden_heavy_min_share": tax["hidden_heavy_min_share"],
    }
    if not force and stage.is_done(out, run_cfg):
        return out

    for col in ("render_ok", "flagged", "hidden_share"):
        df[col] = df.page_id.map(audited[col])
    excluded_domain = df.domain.isin(exclusions["exclude_domains"])
    flagged = df.flagged & ~df.url.isin(exclusions["keep_flagged"])
    left_out = excluded_domain | flagged | ~df.render_ok
    counts = {
        "after_static_filters": len(df),
        "render_failed": int((~df.render_ok).sum()),
        "excluded_domain": int(excluded_domain.sum()),
        "flagged_by_audit": int(df.flagged.sum()),
        "flagged_kept_by_human": int((df.flagged & ~flagged).sum()),
    }
    df = df[~left_out].reset_index(drop=True)
    labels = asyncio.run(_categorise(df))
    df["category"] = [x["category"] if x else None for x in labels]
    df["hard_negative"] = [x["hard_negative"] if x else None for x in labels]
    df["summary"] = [x["summary"] if x else None for x in labels]
    df["hidden_heavy"] = df.hidden_share >= tax["hidden_heavy_min_share"]
    df["usable"] = [bool(x and x["english"] and x["usable"]) for x in labels]
    df.drop(columns=["html"]).to_parquet(out.with_name("test_candidates.parquet"))
    usable = df[df.usable].copy()

    # a fixed pseudo-random order per page (not a shuffle of the whole list), so that leaving a
    # domain out after review only replaces that domain's pages
    recs = sorted(
        usable.to_dict("records"),
        key=lambda r: hashlib.sha1(f"{cfg['seed']}-test-select-{r['page_id']}".encode()).digest(),
    )
    per_domain: Counter[str] = Counter()
    taken: set[str] = set()
    hn_groups: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        if r["hard_negative"] and r["hard_negative"] != "none":
            hn_groups.setdefault(r["hard_negative"], []).append(r)
    picked = _round_robin(hn_groups, n_hn, per_domain, tcfg["max_pages_per_domain"], taken)
    cat_groups: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        cat_groups.setdefault(r["category"], []).append(r)
    picked += _round_robin(
        cat_groups, n_clean - len(picked), per_domain, tcfg["max_pages_per_domain"], taken
    )
    sel = pd.DataFrame(picked).sort_values("page_id").reset_index(drop=True)
    sel["is_hard_negative"] = (sel["hard_negative"].fillna("none") != "none") | sel.hidden_heavy
    sel.to_parquet(out)

    review = (
        sel.groupby("domain")
        .agg(
            pages=("page_id", "size"),
            categories=("category", lambda s: ";".join(sorted(set(s)))),
            hard_negative=("hard_negative", lambda s: ";".join(sorted(set(s) - {"none"}))),
            hidden_heavy_pages=("hidden_heavy", "sum"),
            example_url=("url", "first"),
        )
        .reset_index()
    )
    review.to_csv(
        paths.ANNOTATIONS / ("test_domains_review_mini.csv" if mini else "test_domains_review.csv"),
        index=False,
    )
    stage.write_manifest(
        out,
        run_cfg,
        fetched=n_fetched,
        **counts,
        categorised=len(df),
        usable=len(usable),
        selected=len(sel),
        hard_negatives=int(sel.is_hard_negative.sum()),
        hard_negative_types=sel.hard_negative.value_counts().to_dict(),
        hidden_heavy=int(sel.hidden_heavy.sum()),
        domains=int(sel.domain.nunique()),
        categories=sel.category.value_counts().to_dict(),
    )
    log.info(
        "test pages: %d selected (%d HN) from %d domains",
        len(sel),
        int(sel.is_hard_negative.sum()),
        sel.domain.nunique(),
    )
    return out
