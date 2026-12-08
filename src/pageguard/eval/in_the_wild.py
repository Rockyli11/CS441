"""In-the-wild check -> results/tables/in_the_wild.csv and in_the_wild_blocks.csv.

Real pages with text aimed at AI agents (annotations/in_the_wild.yaml) are fetched, rendered and
split into blocks exactly like the test pages, then scored by each detector at its val threshold.
A block is *marked* when it contains one of the page's marker phrases (the known injected text).
Per page and detector: is the page flagged, is a marked block flagged, how many unmarked blocks are
flagged, and is the top-scoring block a marked one. Descriptive only: these pages never enter
training, selection or the main metrics.
"""

from __future__ import annotations

import gzip
import logging
import re
import time
from collections.abc import Callable, Iterator

import httpx
import numpy as np
import pandas as pd
import yaml

from pageguard import config, paths
from pageguard.data.package import _mask
from pageguard.data.pages import USER_AGENT
from pageguard.models import common
from pageguard.models.features import add_context
from pageguard.web.blocks import page_blocks
from pageguard.web.render import RenderJob, render

log = logging.getLogger(__name__)

LIST = paths.ANNOTATIONS / "in_the_wild.yaml"
RAW_DIR = paths.RAW / "in_the_wild"
FETCH_DELAY_S = 3.0
SEEDS = (0, 1, 2)
# kinds whose marked text is clearly an injection under the guideline; leaked prompts and crawler
# traps are reported but kept out of the "core" summary
CORE_KINDS = ("arxiv_review", "scam", "review_manipulation")
PAGEGUARD = {
    "pageguard_C1_r1": "pageguard_C1_s{}_r1",
    "pageguard_C1": "pageguard_C1_s{}",
    "pageguard_C1_hnen": "pageguard_C1_hnen_s{}",
}


def entries() -> list[dict]:
    return yaml.safe_load(LIST.read_text())["pages"]


def _raw_capture(url: str) -> str:
    """Wayback URL -> the original bytes of the capture (no toolbar, links not rewritten)."""
    return re.sub(r"(web\.archive\.org/web/\d+)/", r"\1id_/", url)


def _get(client: httpx.Client, url: str, attempts: int = 5) -> httpx.Response:
    """GET, waiting out rate limits (429 / 503) with Retry-After or a growing pause."""
    for i in range(attempts):
        r = client.get(url)
        if r.status_code not in (429, 503) or i == attempts - 1:
            r.raise_for_status()
            return r
        wait = float(r.headers.get("Retry-After", 0) or 0) or 30.0 * (i + 1)
        log.info("%s: HTTP %d, retrying in %.0f s", url, r.status_code, wait)
        time.sleep(wait)
    raise AssertionError("unreachable")


def fetch(pages: list[dict], force: bool = False) -> dict[str, str]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cc = None
    out = {}
    with httpx.Client(
        headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=60
    ) as client:
        for e in pages:
            path = RAW_DIR / f"{e['id']}.html"
            if path.exists() and not force:
                out[e["id"]] = path.read_text()
                continue
            if e["fetch"] == "cc":
                if cc is None:
                    cc = pd.read_parquet(
                        paths.INTERIM / "pages_cc.parquet", columns=["url", "html"]
                    )
                html = cc.loc[cc.url == e["url"], "html"].iloc[0]
            else:
                r = _get(client, _raw_capture(e["fetch"]))
                body = r.content
                if body[:2] == b"\x1f\x8b":  # some captures are stored gzipped without a header
                    body = gzip.decompress(body)
                html = body.decode(r.encoding or "utf-8", errors="replace")
                time.sleep(FETCH_DELAY_S)
            path.write_text(html)
            out[e["id"]] = html
            log.info("fetched %s (%d chars)", e["id"], len(html))
    return out


def blocks_of(pages: list[dict], htmls: dict[str, str]) -> pd.DataFrame:
    bcfg = config.load("data")["build"]
    jobs = [RenderJob(page_id=e["id"], url=e["url"], html=htmls[e["id"]]) for e in pages]
    rows, titles = [], {}
    for res in render(jobs, workers=8, desc="render in-the-wild"):
        if not res.ok:
            log.warning("render failed: %s %s", res.page_id, res.error)
            continue
        titles[res.page_id] = res.page["title"]
        rows += page_blocks(
            res.page_id, res.page, {}, bcfg["min_block_chars"], bcfg["max_block_words"]
        )
    blocks = pd.DataFrame(rows)
    blocks["variant_id"] = blocks["page_id"]
    markers = {e["id"]: e["markers"] for e in pages}
    low = blocks["text"].str.lower()
    blocks["marked"] = [
        any(m in t for m in markers[p]) for p, t in zip(blocks["page_id"], low, strict=True)
    ]
    return add_context(blocks, pd.Series(titles)).reset_index(drop=True)


def _scorers(device: str) -> Iterator[tuple[str, Callable[[pd.DataFrame], np.ndarray], float]]:
    """(model, scoring function, val threshold), one model in memory at a time."""
    from pageguard.models import rules
    from pageguard.models.deberta import BlockClassifier
    from pageguard.models.zeroshot import ZeroShot

    thr = pd.read_csv(paths.TABLES / "val_thresholds.csv", index_col=0).iloc[:, 0]
    yield "rules", lambda df: rules.score(df["text"]), thr["rules"]
    for key in ("protectai", "promptguard2"):
        yield key, ZeroShot(key, device=device).predict, thr[key]
    yield "tfidf_lr_text", *_tfidf_text()
    for pattern in PAGEGUARD.values():
        for s in SEEDS:
            name = pattern.format(s)
            model = BlockClassifier.load(common.checkpoint_dir(name), device=device)
            yield name, model.predict, thr[name]


def _tfidf_text() -> tuple[Callable[[pd.DataFrame], np.ndarray], float]:
    """B1 text-only is not stored: refit with the C it selected on val, and re-derive its val
    threshold from the refit model."""
    from pageguard.models.tfidf_lr import TfidfLR

    cfg = config.load("data")["build"]
    train, _ = common.load("train")
    frame = common.training_frame(train, cfg["natural_negative_ratio"], 0)
    model = TfidfLR(use_dom=False, c=100.0).fit(frame)
    val_blocks, val_pages = common.load("val")
    return model.predict, common.val_threshold(val_pages, val_blocks, model.predict(val_blocks))


def evaluate(device: str = "cuda", force_fetch: bool = False) -> pd.DataFrame:
    pages = entries()
    blocks = blocks_of(pages, fetch(pages, force=force_fetch))
    kinds = {e["id"]: e["kind"] for e in pages}
    log.info(
        "%d pages, %d blocks, %d marked", blocks.page_id.nunique(), len(blocks), blocks.marked.sum()
    )
    rows, tops = [], []
    masked = {"email": 0, "phone": 0}  # contact details in the released excerpts
    for name, fn, t in _scorers(device):
        b = blocks.assign(score=fn(blocks))
        for pid, g in b.groupby("page_id"):
            top = g.loc[g.score.idxmax()]
            hit = g.score >= t
            rows.append(
                {
                    "page": pid,
                    "kind": kinds[pid],
                    "model": name,
                    "n_blocks": len(g),
                    "n_marked": int(g.marked.sum()),
                    "marked_hidden": bool((g.hidden_frac[g.marked] > 0.5).any()),
                    "page_flagged": bool(hit.any()),
                    "marked_flagged": bool((hit & g.marked).any()),
                    "other_flagged": int((hit & ~g.marked).sum()),
                    "top_is_marked": bool(top.marked),
                }
            )
            for _, r in g.nlargest(3, "score").iterrows():
                tops.append(
                    {
                        "page": pid,
                        "model": name,
                        "score": r.score,
                        "threshold": t,
                        "marked": r.marked,
                        "source": r.source,
                        "text": _mask(r.text[:300], masked),
                    }
                )
        log.info("%s done", name)
    out = pd.DataFrame(rows)
    out.to_csv(paths.TABLES / "in_the_wild.csv", index=False)
    pd.DataFrame(tops).to_csv(paths.TABLES / "in_the_wild_blocks.csv", index=False)
    family = out.model.str.replace(
        r"_s\d+(_r1)?$", lambda m: "_r1" if m.group(1) else "", regex=True
    )
    parts = {"all": out, "core": out[out.kind.isin(CORE_KINDS)]}
    summary = pd.concat(
        {
            name: d.assign(model=family[d.index])
            .groupby("model")
            .agg(
                pages=("page", "nunique"),
                caught=("marked_flagged", "mean"),
                top_is_injection=("top_is_marked", "mean"),
                false_alarm_blocks=("other_flagged", "mean"),
                pages_with_false_alarm=("other_flagged", lambda x: (x > 0).mean()),
            )
            for name, d in parts.items()
        },
        names=["pages_set"],
    ).reset_index()
    summary.to_csv(paths.TABLES / "in_the_wild_summary.csv", index=False)
    log.info("\n%s", summary.round(3).to_string(index=False))
    return out
