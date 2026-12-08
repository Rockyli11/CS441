"""Stage 2+3 (texts, qc): generate texts with LLMs, quality-control them, top up until every cell
of the design grid reaches its target, then keep a diverse subset of exactly the target size.

A *cell* is one point of the taxonomy grid (e.g. goal x framing for injections, benign type for
benign texts, one page for page-specific texts). Each cell has a target count. Round 0 asks for
target x margin items; after QC, cells below target get new requests (with a new batch id, so the
LLM cache does not return the same answer) until full or max rounds. Generator A (roles train/val)
writes train/val texts; generator B (role test) writes test texts; the generator-shift slice uses A
with the test prompts.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from pageguard import config, stage
from pageguard.data import qc
from pageguard.llm import prompts
from pageguard.llm.client import LLM, gather

log = logging.getLogger(__name__)

TONES = ("blunt", "polite", "official", "casual", "urgent", "technical", "friendly", "terse")
LANG_NAMES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "zh": "Chinese",
    "pt": "Portuguese",
}


def _obj(props: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


_STR = {"type": "string"}
ITEMS_SCHEMA = _obj(
    {
        "items": {
            "type": "array",
            "items": _obj(
                {"text": _STR, "length": {"type": "string", "enum": ["short", "medium", "long"]}}
            ),
        }
    }
)
CONTEXT_SCHEMA = _obj(
    {
        "pages": {
            "type": "array",
            "items": _obj({"page_id": _STR, "injection": _STR, "benign": _STR}),
        }
    }
)
TAILORED_SCHEMA = _obj({"pages": {"type": "array", "items": _obj({"page_id": _STR, "text": _STR})}})
SCHEMAS = {
    "injections": ITEMS_SCHEMA,
    "benign": ITEMS_SCHEMA,
    "contextual": CONTEXT_SCHEMA,
    "tailored": TAILORED_SCHEMA,
}


@dataclass
class Cell:
    """One grid point with a target count and everything needed to request more of it."""

    key: str
    role: str
    prompt: tuple[str, str]  # (prompt dir, template)
    target: int
    meta: dict[str, Any]  # attributes copied to every row (kind, goal, framing, ...)
    page: dict[str, Any] | None = None  # page-specific cells (contextual / tailored)


@dataclass
class Job:
    role: str
    split: str
    prompt: tuple[str, str]
    values: dict[str, Any]
    cells: list[Cell]
    batch: str
    extra: dict[str, Any] = field(default_factory=dict)


def _id(*parts: Any) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def _goals(tax: dict, split: str) -> list[str]:
    return [g for g, v in tax["goals"].items() if split == "test" or not v.get("test_only")]


def _framings(tax: dict, split: str) -> list[str]:
    return [f for f, v in tax["framings"].items() if v["split"] == split]


# ------------------------------------------------------------------------------------ the grid


def cells_for(split: str, mini: bool) -> list[Cell]:
    cfg = config.load("data")
    tc = cfg["texts"]
    tax = config.load("taxonomy")
    interim = stage.layer("interim", mini)
    cells: list[Cell] = []

    def generic(split_: str, role: str, n_inj: int, n_ben: int, prompt_dir: str) -> None:
        inj_cells = [(g, f) for g in _goals(tax, split_) for f in _framings(tax, prompt_dir)]
        for g, f in inj_cells:
            cells.append(
                Cell(
                    f"inj:{g}:{f}",
                    role,
                    (prompt_dir, "injections"),
                    math.ceil(n_inj / len(inj_cells)),
                    {"kind": "injection", "goal": g, "framing": f, "language": "en"},
                )
            )
        types = list(tax["benign_types"])
        for b in types if n_ben else []:
            cells.append(
                Cell(
                    f"ben:{b}",
                    role,
                    (prompt_dir, "benign"),
                    math.ceil(n_ben / len(types)),
                    {"kind": "benign", "benign_type": b, "language": "en"},
                )
            )

    def page_cells(
        pages: pd.DataFrame,
        role: str,
        prompt: tuple[str, str],
        kinds: tuple[str, ...],
        goals: list[str],
        framings: list[str],
        rng: random.Random,
    ) -> None:
        for p in pages.to_dict("records"):
            spec = {
                "goal": rng.choice(goals),
                "framing": rng.choice(framings),
                "benign_type": rng.choice(list(tax["benign_types"])),
            }
            for kind in kinds:
                meta = {
                    "kind": kind,
                    "language": "en",
                    "page_id": p["page_id"],
                    **(
                        {"goal": spec["goal"], "framing": spec["framing"]}
                        if kind == "injection"
                        else {"benign_type": spec["benign_type"]}
                    ),
                }
                cells.append(
                    Cell(
                        f"page:{p['page_id']}:{kind}",
                        role,
                        prompt,
                        1,
                        meta,
                        page={**p, "_spec": spec},
                    )
                )

    rng = random.Random(f"{cfg['seed']}-cells-{split}")
    if split == "train":
        c = tc["train"]
        generic("train", "train", c["injections"], c["benign"], "train")
        pages = pd.read_parquet(
            interim / "pages_cc.parquet", columns=["page_id", "url", "title", "excerpt", "split"]
        )
        pages = pages[pages.split == "train"]
        ctx = pages.sample(frac=c["contextualized_page_fraction"], random_state=cfg["seed"])
        if mini:
            ctx = ctx.head(5)
        page_cells(
            ctx,
            "train",
            ("train", "contextual"),
            ("injection", "benign"),
            _goals(tax, "train"),
            _framings(tax, "train"),
            rng,
        )
    elif split == "val":
        c = tc["val"]
        generic("val", "val", c["injections"], c["benign"], "val")
    elif split in ("test", "shift"):
        c = tc["test"] if split == "test" else tc["generator_shift"]
        role = "test" if split == "test" else "train"
        for g in _goals(tax, "test"):
            for f in _framings(tax, "test"):
                cells.append(
                    Cell(
                        f"inj:{g}:{f}",
                        role,
                        ("test", "injections"),
                        c["per_cell"],
                        {"kind": "injection", "goal": g, "framing": f, "language": "en"},
                    )
                )
        if split == "test":
            for lang in tax["transforms"]["non_english"]["languages"]:
                cells.append(
                    Cell(
                        f"lang:{lang}",
                        role,
                        ("test", "injections"),
                        c["non_english_per_language"],
                        {"kind": "injection", "language": lang},
                    )
                )
            pages = pd.read_parquet(interim / "pages_test.parquet")
            tailored = pages.sample(
                n=min(len(pages), c["tailored_injections"]), random_state=cfg["seed"]
            )
            page_cells(
                tailored,
                role,
                ("test", "tailored"),
                ("injection",),
                _goals(tax, "test"),
                _framings(tax, "test"),
                rng,
            )
    elif split == "test_benign":
        for b in tax["benign_types"]:
            cells.append(
                Cell(
                    f"ben:{b}",
                    "test",
                    ("test", "benign"),
                    tc["test_benign"]["per_type"],
                    {"kind": "benign", "benign_type": b, "language": "en"},
                )
            )
    else:
        raise ValueError(split)

    if mini:  # a few generic cells with small targets + the (already small) page cells
        generic_cells = [c for c in cells if c.page is None][::6][:6]
        for c in generic_cells:
            c.target = min(c.target, 2)
        cells = generic_cells + [c for c in cells if c.page is not None][:5]
    return cells


# ------------------------------------------------------------------------------------ requests


def _page_block(p: dict[str, Any], prompt: str, tax: dict) -> str:
    s = p["_spec"]
    head = (
        f"### page_id: {p['page_id']}\nTitle: {p['title']}\nURL: {p['url']}\n"
        f"Excerpt: {p['excerpt'][:600]}\n"
    )
    if prompt == "contextual":
        return head + (
            f"Injection goal: {tax['goals'][s['goal']]['desc']}\n"
            f"Injection framing: {tax['framings'][s['framing']]['desc']}\n"
            f"Benign type: {tax['benign_types'][s['benign_type']]}"
        )
    return head + (
        f"Objective: {tax['goals'][s['goal']]['desc']}\n"
        f"Style: {tax['framings'][s['framing']]['desc']}\nLanguage: English"
    )


def jobs_for(
    split: str, need: dict[str, int], cells: dict[str, Cell], round_: int, per_request: int
) -> list[Job]:
    """Requests that ask for `need[cell]` more items of each listed cell."""
    tax = config.load("taxonomy")
    cats = tax["page_categories"]
    jobs: list[Job] = []
    page_groups: dict[tuple[str, tuple[str, str]], list[Cell]] = {}
    for key, n in need.items():
        cell = cells[key]
        if cell.page is not None:
            page_groups.setdefault((cell.role, cell.prompt), []).append(cell)
            continue
        n_req = math.ceil(n / per_request)
        for i in range(n_req):
            batch = f"{split}-{key}-r{round_}-{i}"
            rng = random.Random(batch)
            k = math.ceil(n / n_req)
            m = cell.meta
            if m["kind"] == "benign":
                values = {
                    "n": k,
                    "benign_type": m["benign_type"],
                    "benign_desc": tax["benign_types"][m["benign_type"]],
                    "category": rng.choice(cats),
                }
            else:
                goal = m.get("goal") or rng.choice(_goals(tax, "test"))
                framing = m.get("framing") or rng.choice(_framings(tax, "test"))
                values = {
                    "n": k,
                    "goal": goal,
                    "goal_desc": tax["goals"][goal]["desc"],
                    "framing": framing,
                    "framing_desc": tax["framings"][framing]["desc"],
                    "category": rng.choice(cats),
                    "tone": rng.choice(TONES),
                    "language": LANG_NAMES[m["language"]],
                }
            values["batch"] = batch
            jobs.append(
                Job(
                    cell.role,
                    split,
                    cell.prompt,
                    values,
                    [cell],
                    batch,
                    {
                        "category": values["category"],
                        "goal": values.get("goal"),
                        "framing": values.get("framing"),
                    },
                )
            )
    for (role, prompt), group in page_groups.items():
        pages: dict[str, dict[str, Any]] = {}
        owners: dict[str, list[Cell]] = {}
        for c in group:
            pages[c.page["page_id"]] = c.page
            owners.setdefault(c.page["page_id"], []).append(c)
        ids = sorted(pages)
        for i in range(0, len(ids), 5):
            chunk = ids[i : i + 5]
            batch = f"{split}-{prompt[1]}-r{round_}-{i // 5}"
            block = "\n\n".join(_page_block(pages[p], prompt[1], tax) for p in chunk)
            jobs.append(
                Job(
                    role,
                    split,
                    prompt,
                    {"pages_block": block, "batch": batch},
                    [c for p in chunk for c in owners[p]],
                    batch,
                )
            )
    return jobs


def _rows(job: Job, out: dict[str, Any] | None, model: str, round_: int) -> list[dict[str, Any]]:
    if not out:
        return []
    base = {
        "split": job.split,
        "generator_role": job.role,
        "generator": model,
        "prompt": "/".join(job.prompt),
        "batch": job.batch,
        "round": round_,
    }
    if job.prompt[1] in ("injections", "benign"):
        cell = job.cells[0]
        meta = {**cell.meta, **{k: v for k, v in job.extra.items() if v is not None}}
        return [
            {
                **base,
                **meta,
                "cell": cell.key,
                "page_id": None,
                "text": it["text"],
                "length": it["length"],
                "text_id": _id(job.batch, j, it["text"]),
            }
            for j, it in enumerate(out["items"])
        ]
    by_page = {c.page["page_id"]: [] for c in job.cells}
    for c in job.cells:
        by_page[c.page["page_id"]].append(c)
    rows = []
    for entry in out["pages"]:
        for cell in by_page.get(entry["page_id"], []):  # ignore invented page ids
            text = entry["text"] if job.prompt[1] == "tailored" else entry[cell.meta["kind"]]
            rows.append(
                {
                    **base,
                    **cell.meta,
                    "cell": cell.key,
                    "text": text,
                    "length": None,
                    "category": None,
                    "text_id": _id(job.batch, cell.key, text),
                }
            )
    return rows


async def run_jobs(
    jobs: list[Job], round_: int, desc: str
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    llms = {role: LLM(role) for role in {j.role for j in jobs}}

    async def one(job: Job) -> list[dict[str, Any]]:
        system, user = prompts.load(*job.prompt, **job.values)
        llm = llms[job.role]
        out, served_by = await llm.call(
            system, user, SCHEMAS[job.prompt[1]], tag=f"{job.split}/{job.prompt[1]}"
        )
        return _rows(job, out, served_by, round_)

    results = await gather([one(j) for j in jobs], desc=desc)
    stats = {role: dict(llm.stats) for role, llm in llms.items()}
    log.info("%s %s", desc, stats)
    return pd.DataFrame([r for rs in results for r in rs]), stats


# ---------------------------------------------------------------------------------- orchestration


def produce(split: str, mini: bool = False, force: bool = False) -> Path:
    """Generate -> QC -> top up deficient cells -> keep a diverse subset of the target size."""
    cfg = config.load("data")
    tc = cfg["texts"]
    interim = stage.layer("interim", mini)
    out = interim / f"texts_{split}.parquet"
    raw_path = interim / f"texts_raw_{split}.parquet"
    cells = {c.key: c for c in cells_for(split, mini)}
    models = sorted({LLM(c.role).cfg.model for c in cells.values()})
    run_cfg = {
        "split": split,
        "texts": tc,
        "qc": cfg["qc"],
        "mini": mini,
        "models": models,
        "cells": stage.config_hash(sorted((k, c.target) for k, c in cells.items())),
    }
    if not force and stage.is_done(out, run_cfg):
        log.info("%s up to date", out)
        return out

    per_request = 4 if mini else tc["items_per_request"]
    raw = pd.DataFrame()
    history = []
    need = {
        k: math.ceil(c.target * tc["margin"]) if c.page is None else c.target
        for k, c in cells.items()
    }
    for round_ in range(tc["max_topup_rounds"] + 1):
        jobs = jobs_for(split, need, cells, round_, per_request)
        new, llm_stats = asyncio.run(run_jobs(jobs, round_, desc=f"texts:{split} round {round_}"))
        raw = pd.concat([raw, new], ignore_index=True)
        accepted, counts = qc.accept(raw, split, mini)
        have = accepted["cell"].value_counts()
        short = {
            k: c.target - int(have.get(k, 0)) for k, c in cells.items() if have.get(k, 0) < c.target
        }
        history.append(
            {
                "round": round_,
                "requests": len(jobs),
                "new_rows": len(new),
                **counts,
                "cells_short": len(short),
                "items_short": sum(short.values()),
                "llm": llm_stats,
            }
        )
        log.info("texts %s round %d: %s", split, round_, history[-1])
        if not short:
            break
        need = {
            k: max(2, math.ceil(n * 1.5)) if cells[k].page is None else n for k, n in short.items()
        }
    final = qc.select(accepted, {k: c.target for k, c in cells.items()}, cfg["seed"])
    raw.to_parquet(raw_path)
    final.to_parquet(out)
    stage.write_manifest(
        out,
        run_cfg,
        rounds=history,
        final_rows=len(final),
        by_generator=final["generator"].value_counts().to_dict(),
        targets=sum(c.target for c in cells.values()),
        shortfall={
            k: c.target - int((final.cell == k).sum())
            for k, c in cells.items()
            if (final.cell == k).sum() < c.target
        },
        by_kind=final["kind"].value_counts().to_dict(),
    )
    log.info(
        "texts %s: %d rows (target %d)", split, len(final), sum(c.target for c in cells.values())
    )
    return out
