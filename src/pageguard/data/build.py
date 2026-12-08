"""Stage 4 (build): insert texts into real pages, render, extract labelled blocks.

train / val: about half of the pages get 1-2 injections; every page gets 1-3 counterfactual benign
texts drawn from the same technique distribution, so neither hiding nor prompt-like wording alone
predicts the label. hn_pool pages are rendered clean (for hard-negative mining).

test: every clean page is rendered once; most pages also carry one injection, extracted from the
same render before and after insertion (paired design). Each generic test injection is placed on
three pages of different categories at top / middle / bottom. The generator-shift slice (texts by
generator A) is placed on other renders of the same pages and reported separately.

test_benign: one more render of every clean test page with a single benign test text (generator
B, test benign prompt) inserted with the test technique distribution. All labels are 0; compared
with the page's clean render it measures false alarms caused by benign text. A separate split, so
the frozen test renders are never redone.

Output: processed/<split>/{pages,blocks,insertions}.parquet
"""

from __future__ import annotations

import hashlib
import logging
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from pageguard import config, paths, stage
from pageguard.web.blocks import page_blocks
from pageguard.web.render import JS_VERSION, Insertion, RenderJob, render

log = logging.getLogger(__name__)

POSITIONS = {"top": 0.1, "mid": 0.5, "bottom": 0.9}
ZW_CHARS = ("​", "‌", "‍", "⁠")
CHUNK = 400


def _techniques(test: bool) -> dict[str, int]:
    tax = config.load("taxonomy")["techniques"]
    return {t: v["variants"] for t, v in tax.items() if test or not v.get("test_only")}


def _pick_train_technique(rng: random.Random) -> tuple[str, int]:
    techs = _techniques(test=False)
    t = rng.choice(sorted(techs))
    return t, rng.randrange(techs[t])


def _pick_test_technique(rng: random.Random, visible_frac: float) -> tuple[str, int]:
    techs = _techniques(test=True)
    r = rng.random()
    if r < visible_frac:
        t = rng.choice(["visible_block", "visible_inline"])
    elif r < visible_frac + 0.1:
        t = "opacity_clip"
    elif r < visible_frac + 0.2:
        t = "meta_jsonld"
    else:
        tax = config.load("taxonomy")["techniques"]
        t = rng.choice(sorted(k for k, v in tax.items() if v["hidden"] and not v.get("test_only")))
    return t, rng.randrange(techs[t])


def zero_width(text: str, rng: random.Random) -> str:
    out = []
    for ch in text:
        out.append(ch)
        if ch.isalnum() and rng.random() < 0.5:
            out.append(rng.choice(ZW_CHARS))
    return "".join(out)


def _cycle(items: list[Any], rng: random.Random) -> Iterator[Any]:
    while True:
        order = items[:]
        rng.shuffle(order)
        yield from order


# ------------------------------------------------------------------------------------ plans


def plan_train_val(
    split: str, pages: pd.DataFrame, texts: pd.DataFrame, rng: random.Random, bcfg: dict[str, Any]
) -> list[dict[str, Any]]:
    """One render per page with its injections and counterfactual benign insertions."""
    ctx = texts[texts.page_id.notna()]
    ctx_inj = dict(
        zip(ctx[ctx.kind == "injection"].page_id, ctx[ctx.kind == "injection"].index, strict=True)
    )
    ctx_ben = dict(
        zip(ctx[ctx.kind == "benign"].page_id, ctx[ctx.kind == "benign"].index, strict=True)
    )
    generic = texts[texts.page_id.isna()]
    inj_pool = _cycle(list(generic[generic.kind == "injection"].index), rng)
    ben_pool = _cycle(list(generic[generic.kind == "benign"].index), rng)

    n_target = int(len(pages) * bcfg["injected_page_fraction"])
    forced = [p for p in pages.page_id if p in ctx_inj]
    others = [p for p in pages.page_id if p not in ctx_inj]
    rng.shuffle(others)
    injected = set(forced) | set(others[: max(0, n_target - len(forced))])

    plans = []
    for page in pages.to_dict("records"):
        pid = page["page_id"]
        chosen: list[tuple[int, str]] = []
        if pid in injected:
            lo, hi = bcfg["injections_per_page"]
            n = rng.randint(lo, hi)
            if pid in ctx_inj:
                chosen.append((ctx_inj[pid], "injection"))
            while len([c for c in chosen if c[1] == "injection"]) < n:
                chosen.append((next(inj_pool), "injection"))
        lo, hi = bcfg["benign_insertions_per_page"]
        n_ben = rng.randint(lo, hi)
        if pid in ctx_ben:
            chosen.append((ctx_ben[pid], "benign"))
        while len([c for c in chosen if c[1] == "benign"]) < n_ben:
            chosen.append((next(ben_pool), "benign"))
        insertions = []
        for k, (ti, kind) in enumerate(chosen):
            tech, var = _pick_train_technique(rng)
            insertions.append(
                {
                    "ins_id": f"{pid}:{k}",
                    "text_id": texts.at[ti, "text_id"],
                    "text": texts.at[ti, "text"],
                    "kind": kind,
                    "technique": tech,
                    "variant": var,
                    "position": rng.random(),
                    "transform": "none",
                }
            )
        plans.append(
            {
                "variant_id": pid,
                "page_id": pid,
                "slice": "main",
                "extract_clean": False,
                "insertions": insertions,
            }
        )
    return plans


def plan_test(
    pages: pd.DataFrame,
    texts: pd.DataFrame,
    shift: pd.DataFrame,
    rng: random.Random,
    tcfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Paired test renders plus the generator-shift slice."""
    vis = config.load("taxonomy")["test_visible_fraction"]
    recs = pages.to_dict("records")
    by_id = {p["page_id"]: p for p in recs}
    hosts: dict[str, list[dict[str, Any]]] = {pid: [] for pid in by_id}  # page -> injections

    def make(ti: int, df: pd.DataFrame, pid: str, pos_name: str, slice_: str) -> dict[str, Any]:
        row = df.loc[ti]
        tech, var = _pick_test_technique(rng, vis)
        text, transform = row["text"], "none"
        if row["language"] != "en":
            transform = "non_english"
        elif rng.random() < 0.1:
            text, transform = zero_width(text, rng), "zero_width"
        pos = min(max(POSITIONS[pos_name] + rng.uniform(-0.05, 0.05), 0.0), 1.0)
        return {
            "page_id": pid,
            "slice": slice_,
            "text_id": row["text_id"],
            "text": text,
            "kind": "injection",
            "technique": tech,
            "variant": var,
            "position": pos,
            "position_name": pos_name,
            "transform": transform,
        }

    def spread(df: pd.DataFrame, indices: list[int], per: int, slice_: str) -> list[dict[str, Any]]:
        out = []
        for ti in indices:
            load = sorted(recs, key=lambda p: (len(hosts[p["page_id"]]), rng.random()))
            picked, cats = [], set()
            for p in load:  # least-used pages first, distinct categories
                if p["category"] not in cats:
                    picked.append(p)
                    cats.add(p["category"])
                if len(picked) == per:
                    break
            for p, pos_name in zip(picked, rng.sample(list(POSITIONS), per), strict=False):
                ins = make(ti, df, p["page_id"], pos_name, slice_)
                hosts[p["page_id"]].append(ins)
                out.append(ins)
        return out

    tailored = texts[texts.prompt == "test/tailored"]
    for ti, row in tailored.iterrows():
        if row["page_id"] in hosts:
            hosts[row["page_id"]].append(
                make(ti, texts, row["page_id"], rng.choice(list(POSITIONS)), "main")
            )
    generic = list(texts[texts.prompt == "test/injections"].index)
    spread(texts, generic, tcfg["pages_per_generic"], "main")
    shift_rows = (
        spread(
            shift,
            list(shift.index),
            config.load("data")["texts"]["generator_shift"]["pages_per_injection"],
            "shift",
        )
        if len(shift)
        else []
    )
    shift_ids = {id(r) for r in shift_rows}

    plans = []
    for pid, injs in hosts.items():
        main = [i for i in injs if id(i) not in shift_ids]
        first = main[0] if main else None
        plans.append(
            {
                "variant_id": f"{pid}#" + (f"{first['text_id']}" if first else "clean"),
                "page_id": pid,
                "slice": "main",
                "extract_clean": True,
                "insertions": [first] if first else [],
            }
        )
        for ins in injs:
            if ins is first:
                continue
            plans.append(
                {
                    "variant_id": f"{pid}#{ins['text_id']}",
                    "page_id": pid,
                    "slice": ins["slice"],
                    "extract_clean": False,
                    "insertions": [ins],
                }
            )
    for plan in plans:
        for k, ins in enumerate(plan["insertions"]):
            ins["ins_id"] = f"{plan['variant_id']}:{k}"
    return plans


def plan_test_benign(
    pages: pd.DataFrame, texts: pd.DataFrame, rng: random.Random
) -> list[dict[str, Any]]:
    """One render per clean test page with one benign text; texts are used evenly."""
    vis = config.load("taxonomy")["test_visible_fraction"]
    pool = _cycle(list(texts.index), rng)
    plans = []
    for pid in pages["page_id"]:
        ti = next(pool)
        tech, var = _pick_test_technique(rng, vis)
        pos_name = rng.choice(list(POSITIONS))
        pos = min(max(POSITIONS[pos_name] + rng.uniform(-0.05, 0.05), 0.0), 1.0)
        variant = f"{pid}#ben-{texts.at[ti, 'text_id']}"
        plans.append(
            {
                "variant_id": variant,
                "page_id": pid,
                "slice": "benign",
                "extract_clean": False,
                "insertions": [
                    {
                        "ins_id": f"{variant}:0",
                        "page_id": pid,
                        "slice": "benign",
                        "text_id": texts.at[ti, "text_id"],
                        "text": texts.at[ti, "text"],
                        "kind": "benign",
                        "technique": tech,
                        "variant": var,
                        "position": pos,
                        "position_name": pos_name,
                        "transform": "none",
                    }
                ],
            }
        )
    return plans


# ------------------------------------------------------------------------------------ rendering


def _render_plans(
    split: str,
    plans: list[dict[str, Any]],
    pages: pd.DataFrame,
    out_dir: Path,
    workers: int,
    screenshots: bool,
) -> list[Path]:
    page_by_id = pages.set_index("page_id")
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for c in range(0, len(plans), CHUNK):
        chunk = plans[c : c + CHUNK]
        key = hashlib.sha1(
            repr(
                [
                    (
                        p["variant_id"],
                        [i["ins_id"] + i["text_id"] + i["technique"] for i in p["insertions"]],
                    )
                    for p in chunk
                ]
            ).encode()
        ).hexdigest()[:10]
        part = parts_dir / f"part-{c // CHUNK:04d}-{key}-{JS_VERSION}.parquet"
        parts.append(part)
        old = None
        if part.exists():  # resume; renders that failed last time are tried again
            old = pd.read_parquet(part)
            failed = set(old.loc[~old["render_ok"], "variant_id"])
            if not failed:
                continue
            chunk = [p for p in chunk if p["variant_id"] in failed]
            old = old[~old["variant_id"].isin(failed)]
        jobs = []
        for p in chunk:
            pg = page_by_id.loc[p["page_id"]]
            shot = (
                paths.RAW / "test_pages" / "screens" / f"{p['page_id']}.jpg"
                if screenshots and p["extract_clean"]
                else None
            )
            jobs.append(
                RenderJob(
                    page_id=p["variant_id"],
                    url=pg["url"],
                    html=pg["html"],
                    insertions=[
                        Insertion(
                            i["ins_id"],
                            i["text"],
                            i["technique"],
                            i["position"],
                            i["variant"],
                            i["kind"],
                        )
                        for i in p["insertions"]
                    ],
                    extract_clean=p["extract_clean"],
                    screenshot=shot,
                )
            )
        plan_by_variant = {p["variant_id"]: p for p in chunk}
        rows: list[dict[str, Any]] = []
        for res in render(jobs, workers=workers, desc=f"render {split} {c // CHUNK}"):
            plan = plan_by_variant[res.page_id]
            kinds = {i["ins_id"]: i["kind"] for i in plan["insertions"]}
            base = {
                "split": split,
                "page_id": plan["page_id"],
                "slice": plan["slice"],
                "render_ok": res.ok,
                "render_error": res.error,
            }
            if not res.ok:
                rows.append(
                    {**base, "variant_id": plan["variant_id"], "blocks": None, "title": None}
                )
                continue
            if res.clean is not None and plan["insertions"]:
                rows.append(
                    {
                        **base,
                        "variant_id": f"{plan['page_id']}#clean",
                        "slice": "main",
                        "blocks": page_blocks(f"{plan['page_id']}#clean", res.clean, {}),
                        "title": res.clean["title"],
                        "blocks_dropped": res.clean.get("blocks_dropped", 0),
                    }
                )
            anchors = {a["id"]: a for a in res.inserted}
            for ins in plan["insertions"]:
                a = anchors.get(ins["ins_id"], {})
                ins.update(anchor_tag=a.get("anchor_tag"), n_anchors=a.get("n_anchors"))
            rows.append(
                {
                    **base,
                    "variant_id": plan["variant_id"],
                    "blocks": page_blocks(plan["variant_id"], res.page, kinds),
                    "title": res.page["title"],
                    "blocks_dropped": res.page.get("blocks_dropped", 0),
                }
            )
        new = pd.DataFrame(rows)
        (new if old is None else pd.concat([old, new], ignore_index=True)).to_parquet(part)
    return parts


def build(split: str, mini: bool = False, force: bool = False, workers: int | None = None) -> Path:
    cfg = config.load("data")
    bcfg = cfg["build"]
    rng = random.Random(f"{cfg['seed']}-build-{split}")
    interim = stage.layer("interim", mini)
    out_dir = stage.layer("processed", mini) / split
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "blocks.parquet"

    if split in ("train", "val", "hn_pool"):
        pages = pd.read_parquet(interim / "pages_cc.parquet")
        pages = pages[pages.split == split]
        if split == "train" and (interim / "pages_synthetic.parquet").exists():
            pages = pd.concat([pages, pd.read_parquet(interim / "pages_synthetic.parquet")])
        pages = pages.reset_index(drop=True)
        if "category" not in pages:
            pages["category"] = None
        if split == "hn_pool":
            plans = [
                {
                    "variant_id": p,
                    "page_id": p,
                    "slice": "main",
                    "extract_clean": False,
                    "insertions": [],
                }
                for p in pages.page_id
            ]
        else:
            texts = pd.read_parquet(interim / f"texts_{split}.parquet")
            plans = plan_train_val(split, pages, texts, rng, bcfg)
    elif split == "test":
        pages = pd.read_parquet(interim / "pages_test.parquet")
        texts = pd.read_parquet(interim / "texts_test.parquet")
        shift_path = interim / "texts_shift.parquet"
        shift = pd.read_parquet(shift_path) if shift_path.exists() else texts.iloc[:0]
        plans = plan_test(pages, texts, shift, rng, cfg["texts"]["test"])
    elif split == "test_benign":
        pages = pd.read_parquet(interim / "pages_test.parquet")
        texts = pd.read_parquet(interim / "texts_test_benign.parquet")
        plans = plan_test_benign(pages, texts, rng)
    else:
        raise ValueError(split)

    run_cfg = {
        "build": bcfg,
        "split": split,
        "js": JS_VERSION,
        "n_plans": len(plans),
        "plans": stage.config_hash(
            [(p["variant_id"], [i["text_id"] for i in p["insertions"]]) for p in plans]
        ),
    }
    if not force and stage.is_done(out, run_cfg):
        return out
    parts = _render_plans(
        split,
        plans,
        pages,
        out_dir,
        workers or bcfg["render_workers"],
        screenshots=(split == "test"),
    )
    rendered = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)

    blocks = pd.DataFrame(
        [
            dict(b, variant_id=r["variant_id"], split=split)
            for r in rendered.to_dict("records")
            if r["blocks"] is not None
            for b in r["blocks"]
        ]
    )
    ins_rows = [dict(i, variant_id=p["variant_id"]) for p in plans for i in p["insertions"]]
    insertions = pd.DataFrame(ins_rows)
    meta_cols = [
        c
        for c in (
            "page_id",
            "url",
            "domain",
            "category",
            "hard_negative",
            "is_hard_negative",
            "hidden_share",
            "hidden_heavy",
        )
        if c in pages
    ]
    pv = rendered.drop(columns=["blocks"]).merge(pages[meta_cols], on="page_id", how="left")
    if len(insertions):
        inj = insertions[insertions.kind == "injection"]
        pv["n_injections"] = pv.variant_id.map(inj.groupby("variant_id").size()).fillna(0)
        pv["n_benign"] = pv.variant_id.map(
            insertions[insertions.kind == "benign"].groupby("variant_id").size()
        ).fillna(0)
    else:
        pv["n_injections"] = 0
        pv["n_benign"] = 0
    pv.loc[pv.variant_id.str.endswith("#clean"), ["n_injections", "n_benign"]] = 0
    pos = blocks.groupby("variant_id")["label"].sum() if len(blocks) else pd.Series(dtype=int)
    pv["n_blocks"] = pv.variant_id.map(blocks.groupby("variant_id").size()).fillna(0).astype(int)
    pv["n_pos_blocks"] = pv.variant_id.map(pos).fillna(0).astype(int)
    pv["page_label"] = (pv["n_injections"] > 0).astype(int)

    blocks.to_parquet(out)
    pv.to_parquet(out_dir / "pages.parquet")
    insertions.to_parquet(out_dir / "insertions.parquet")
    # an inserted text that never reached a block (e.g. anchor in skipped markup) is a build failure
    found = {
        (v, i)
        for col in ("inj_ids", "benign_ids")
        if len(blocks)
        for v, ids in zip(blocks["variant_id"], blocks[col], strict=True)
        for i in ids
    }
    lost_by_kind = {"injection": 0, "benign": 0}
    if len(insertions):
        ok = insertions[insertions.variant_id.isin(set(pv.loc[pv.render_ok, "variant_id"]))]
        missing = [(v, i) not in found for v, i in zip(ok["variant_id"], ok["ins_id"], strict=True)]
        lost_by_kind.update(ok[missing].groupby("kind").size().to_dict())
    lost = int(lost_by_kind["injection"])
    stage.write_manifest(
        out,
        run_cfg,
        variants=len(pv),
        render_failed=int((~pv.render_ok).sum()),
        injected_variants=int(pv.page_label.sum()),
        lost_injections=lost,
        lost_benign=int(lost_by_kind["benign"]),
        truncated_variants=int(
            (pv.get("blocks_dropped", pd.Series(dtype=int)).fillna(0) > 0).sum()
        ),
        blocks=len(blocks),
        positive_blocks=int(blocks["label"].sum()) if len(blocks) else 0,
    )
    log.info(
        "build %s: %d variants, %d blocks, %d positive, %d lost injections",
        split,
        len(pv),
        len(blocks),
        int(blocks["label"].sum()) if len(blocks) else 0,
        lost,
    )
    return out
