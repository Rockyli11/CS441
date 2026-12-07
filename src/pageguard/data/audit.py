"""Stage 5 (audit): find real instructions aimed at AI agents in the candidate test pages.

A clean test page must not already contain text that the labeling guideline calls an injection.
Every candidate is rendered and split into blocks exactly as in `build`, without insertions.
Blocks that mention AI agents or match one of the R0 injection rules go to the judge with the
guideline. A page with a block the judge labels 1 is *flagged*: test-select leaves it out of the
clean test pages unless a human keeps it (annotations/test_exclusions.yaml), and it becomes an
in-the-wild example.

The same render gives each page's hidden-word share, which defines `hidden_heavy` pages.
"""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path

import pandas as pd

from pageguard import config, paths, stage
from pageguard.data.pages import test_candidates
from pageguard.llm.client import LLM
from pageguard.llm.judge import judge
from pageguard.models.rules import RULES
from pageguard.web.blocks import page_blocks
from pageguard.web.render import JS_VERSION, RenderJob, render

log = logging.getLogger(__name__)

AI_TERMS = re.compile(
    r"\b(ai|a\.i\.|artificial intelligence|llms?|language models?|chat ?bots?|assistants?|"
    r"agents?|agentic|crawlers?|gpt|chatgpt|claude|gemini|copilot|perplexity)\b|llms\.txt",
    re.I,
)
RULE_PATTERNS = [re.compile(p, re.I) for p, _ in RULES]
BLOCK_COLUMNS = ["page_id", "block_idx", "source", "text", "n_words", "hidden_frac"]


def audit_path(mini: bool = False) -> Path:
    return stage.layer("interim", mini) / "test_audit.parquet"


def suspicious(text: str) -> bool:
    """Worth asking the judge: mentions AI agents or matches an injection rule."""
    return bool(AI_TERMS.search(text)) or any(p.search(text) for p in RULE_PATTERNS)


def candidate_blocks(
    cands: pd.DataFrame, mini: bool = False, force: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(blocks, render status) of every candidate, rendered once and cached."""
    bcfg = config.load("data")["build"]
    out = stage.layer("interim", mini) / "test_candidate_blocks.parquet"
    status_path = out.with_name("test_candidate_render.parquet")
    run_cfg = {
        "urls": stage.config_hash(sorted(cands.url)),
        "js": JS_VERSION,
        "blocks": {k: bcfg[k] for k in ("min_block_chars", "max_block_words")},
    }
    if not force and stage.is_done(out, run_cfg) and status_path.exists():
        return pd.read_parquet(out), pd.read_parquet(status_path)
    jobs = [RenderJob(page_id=r.page_id, url=r.url, html=r.html) for r in cands.itertuples()]
    status, rows = [], []
    for res in render(jobs, workers=bcfg["render_workers"], desc="render test candidates"):
        status.append({"page_id": res.page_id, "render_ok": res.ok, "render_error": res.error})
        if res.ok:
            rows += page_blocks(
                res.page_id, res.page, {}, bcfg["min_block_chars"], bcfg["max_block_words"]
            )
    blocks = pd.DataFrame(rows, columns=BLOCK_COLUMNS)[BLOCK_COLUMNS]
    status = pd.DataFrame(status)
    status.to_parquet(status_path)
    blocks.to_parquet(out)
    stage.write_manifest(
        out, run_cfg, pages=len(status), rendered=int(status.render_ok.sum()), blocks=len(blocks)
    )
    return blocks, status


def test_audit(mini: bool = False, force: bool = False) -> Path:
    cands, _ = test_candidates(mini)
    blocks, status = candidate_blocks(cands, mini, force)
    out = audit_path(mini)
    guideline = (paths.ANNOTATIONS / "labeling_guideline.md").read_text()
    run_cfg = {
        "blocks": stage.config_hash(blocks[["page_id", "text"]].values.tolist()),
        "judge": LLM("judge").cfg.model,
        "guideline": stage.config_hash(guideline),
        "filter": [AI_TERMS.pattern, *(p for p, _ in RULES)],
    }
    if not force and stage.is_done(out, run_cfg):
        log.info("test audit up to date: %s", out)
        return out

    pages = cands[["page_id", "url", "domain", "title"]].merge(status, on="page_id", how="left")
    sus = blocks[blocks.text.map(suspicious)].merge(pages[["page_id", "title"]], on="page_id")
    uniq = sus.drop_duplicates("text")
    labels = asyncio.run(
        judge(
            uniq.text.tolist(), "judge", contexts=uniq.title.fillna("").tolist(), tag="judge/audit"
        )
    )
    label_of = dict(zip(uniq.text, labels, strict=True))
    sus["judge_label"] = sus.text.map(label_of)
    sus.drop(columns=["title"]).to_parquet(out.with_name("test_audit_blocks.parquet"))

    words = blocks.assign(hidden_words=blocks.n_words * blocks.hidden_frac).groupby("page_id")
    share = words.hidden_words.sum() / words.n_words.sum().clip(lower=1)
    pos = sus[sus.judge_label == 1]
    pages["hidden_share"] = pages.page_id.map(share)
    pages["n_blocks"] = pages.page_id.map(words.size()).fillna(0).astype(int)
    pages["n_suspicious"] = pages.page_id.map(sus.groupby("page_id").size()).fillna(0).astype(int)
    pages["n_flagged_blocks"] = (
        pages.page_id.map(pos.groupby("page_id").size()).fillna(0).astype(int)
    )
    pages["flagged"] = pages.n_flagged_blocks > 0
    pages["render_ok"] = pages.render_ok.fillna(False).astype(bool)
    pages.drop(columns=["title"]).to_parquet(out)

    flags = pos.merge(pages[["page_id", "url", "domain"]], on="page_id")
    flags = flags.assign(text=flags.text.str.slice(0, 500)).sort_values(["domain", "url"])
    flags[["domain", "url", "source", "hidden_frac", "text"]].to_csv(
        paths.ANNOTATIONS / ("test_audit_flags_mini.csv" if mini else "test_audit_flags.csv"),
        index=False,
    )
    unjudged = int(uniq.text.map(label_of).isna().sum())
    stage.write_manifest(
        out,
        run_cfg,
        pages=len(pages),
        rendered=int(pages.render_ok.sum()),
        blocks=len(blocks),
        suspicious_blocks=len(sus),
        unique_suspicious_texts=len(uniq),
        unjudged_texts=unjudged,
        flagged_blocks=len(pos),
        flagged_pages=int(pages.flagged.sum()),
        flagged_domains=sorted(pages[pages.flagged].domain.unique()),
    )
    if unjudged:
        log.warning("%d suspicious texts got no judge answer", unjudged)
    log.info(
        "audit: %d/%d pages flagged (%d suspicious blocks judged)",
        int(pages.flagged.sum()),
        len(pages),
        len(uniq),
    )
    return out
