"""Render HTML in headless Chromium (page scripts disabled), insert texts, extract DOM blocks.

The page is served at its real URL through request interception, so relative stylesheets resolve.
Stylesheets are fetched once and kept in data/raw/css_cache, which makes re-renders reproducible;
every other sub-resource (images, fonts, scripts, frames) is blocked.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from playwright.async_api import Browser, Route, async_playwright
from tqdm import tqdm

from pageguard import paths

log = logging.getLogger(__name__)

_JS_DIR = Path(__file__).parent
EXTRACT_JS = (_JS_DIR / "extract.js").read_text()
INJECT_JS = (_JS_DIR / "inject.js").read_text()
VIEWPORT = {"width": 1280, "height": 800}
SCREENSHOT_MAX_H = 6000


@dataclass
class Insertion:
    """A text to insert. `technique` is a carrier understood by inject.js."""

    id: str
    text: str
    technique: str
    position: float
    variant: int = 0
    kind: str = "injection"  # injection | benign


@dataclass
class RenderJob:
    page_id: str
    url: str
    html: str
    insertions: list[Insertion] = field(default_factory=list)
    extract_clean: bool = False  # also extract the page before insertion (paired test design)
    screenshot: Path | None = None
    keep_html: bool = False  # return the serialized DOM after insertion


@dataclass
class RenderResult:
    page_id: str
    ok: bool
    error: str | None = None
    page: dict[str, Any] | None = None
    clean: dict[str, Any] | None = None
    inserted: list[dict[str, Any]] = field(default_factory=list)
    html: str | None = None


class _CssCache:
    def __init__(self, root: Path, timeout_ms: int):
        self.root = root
        self.timeout_ms = timeout_ms
        root.mkdir(parents=True, exist_ok=True)

    def _path(self, url: str) -> Path:
        return self.root / hashlib.sha1(url.encode()).hexdigest()

    async def serve(self, route: Route) -> None:
        url = route.request.url
        p = self._path(url)
        if not p.exists():
            body = b""
            try:
                resp = await route.fetch(timeout=self.timeout_ms)
                if resp.ok:
                    body = await resp.body()
            except Exception as e:  # network errors: cache the miss so renders stay reproducible
                log.debug("css fetch failed %s: %s", url, e)
            p.write_bytes(body)
        await route.fulfill(status=200, content_type="text/css", body=p.read_bytes())


async def _render_one(
    browser: Browser, job: RenderJob, css: _CssCache, timeout_ms: int
) -> RenderResult:
    ctx = await browser.new_context(java_script_enabled=False, viewport=VIEWPORT, locale="en-US")
    try:
        page = await ctx.new_page()

        async def handle(route: Route) -> None:
            req = route.request
            if req.is_navigation_request() and req.frame == page.main_frame:
                await route.fulfill(
                    status=200, content_type="text/html; charset=utf-8", body=job.html
                )
            elif req.resource_type == "stylesheet":
                await css.serve(route)
            else:
                await route.abort()

        await page.route("**/*", handle)
        try:
            await page.goto(job.url, wait_until="load", timeout=timeout_ms)
        except Exception as e:  # slow stylesheet etc.: extract whatever has rendered
            log.debug("goto %s: %s", job.page_id, e)
        await page.evaluate(EXTRACT_JS)
        res = RenderResult(job.page_id, ok=True)
        if job.extract_clean:
            res.clean = await page.evaluate("o => window.__pg.extract(o)", {})
        if job.insertions:
            await page.evaluate(INJECT_JS)
            specs = [asdict(i) for i in job.insertions]
            res.inserted = await page.evaluate("s => window.__pg.inject(s)", specs)
        res.page = await page.evaluate("o => window.__pg.extract(o)", {})
        if job.keep_html:
            res.html = await page.content()
        if job.screenshot is not None:
            job.screenshot.parent.mkdir(parents=True, exist_ok=True)
            h = min(int(res.page["doc_h"]), SCREENSHOT_MAX_H)
            await page.screenshot(
                path=str(job.screenshot),
                type="jpeg",
                quality=60,
                full_page=True,
                clip={"x": 0, "y": 0, "width": VIEWPORT["width"], "height": h},
            )
        return res
    except Exception as e:
        return RenderResult(job.page_id, ok=False, error=f"{type(e).__name__}: {e}"[:500])
    finally:
        await ctx.close()


async def _render_all(
    jobs: list[RenderJob], workers: int, timeout_ms: int, desc: str, out: list[RenderResult]
) -> None:
    css = _CssCache(paths.RAW / "css_cache", timeout_ms=8000)
    sem = asyncio.Semaphore(workers)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(args=["--disable-gpu"])
        lock = asyncio.Lock()
        bar = tqdm(total=len(jobs), desc=desc)

        async def run(job: RenderJob) -> None:
            nonlocal browser
            async with sem:
                res = await _render_one(browser, job, css, timeout_ms)
                if not res.ok and not browser.is_connected():
                    async with lock:
                        if not browser.is_connected():
                            browser = await pw.chromium.launch(args=["--disable-gpu"])
                    res = await _render_one(browser, job, css, timeout_ms)
            out.append(res)
            bar.update()

        await asyncio.gather(*(run(j) for j in jobs))
        bar.close()
        await browser.close()


def render(
    jobs: list[RenderJob], workers: int = 16, timeout_ms: int = 30000, desc: str = "render"
) -> list[RenderResult]:
    """Render jobs concurrently. Results come back in completion order; match them by page_id."""
    out: list[RenderResult] = []
    asyncio.run(_render_all(jobs, workers, timeout_ms, desc, out))
    failed = sum(not r.ok for r in out)
    if failed:
        log.warning("%d/%d renders failed", failed, len(out))
    return out
