"""Train detectors and write block predictions for val / test (and hn_pool when mining).

Model names (prediction files under processed/preds/<name>/):
  rules, protectai, promptguard2           reference detectors (no training)
  dom_gbt                                  B0: DOM features only
  tfidf_lr_text, tfidf_lr                  B1: text-only / text + DOM (C chosen on val)
  deberta_<C0|C1|C2>_<dom|nodom>[_s<seed>] PageGuard round 1
  <round-1 name>_hn                        PageGuard round 2 (with mined hard negatives)
  ablation names: see TRAIN_LEVELS and loto_*
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from pageguard import config, paths, stage
from pageguard.llm.judge import judge
from pageguard.models import common, dom_gbt, rules
from pageguard.models.deberta import BlockClassifier, DebertaConfig
from pageguard.models.features import add_context
from pageguard.models.tfidf_lr import TfidfLR

log = logging.getLogger(__name__)

# cumulative training-data levels for the data ablation
TRAIN_LEVELS = ("injection_only", "counterfactual", "synthetic_pages", "contextual")


def _with_context(blocks: pd.DataFrame, pages: pd.DataFrame) -> pd.DataFrame:
    return add_context(blocks, pages.set_index("variant_id")["title"]).sort_index()


def train_subset(blocks: pd.DataFrame, level: str, mini: bool) -> pd.DataFrame:
    """Restrict training blocks to a cumulative data level (see TRAIN_LEVELS)."""
    keep = TRAIN_LEVELS.index(level)
    out = blocks
    if keep < TRAIN_LEVELS.index("contextual"):
        texts = pd.read_parquet(stage.layer("interim", mini) / "texts_train.parquet")
        ins = pd.read_parquet(stage.layer("processed", mini) / "train" / "insertions.parquet")
        ctx_ids = set(texts[texts.prompt == "train/contextual"]["text_id"])
        ctx_ins = set(ins[ins.text_id.isin(ctx_ids)]["ins_id"])
        has_ctx = out["inj_ids"].map(lambda xs: bool(set(xs) & ctx_ins)) | out["benign_ids"].map(
            lambda xs: bool(set(xs) & ctx_ins)
        )
        out = out[~has_ctx]
    if keep < TRAIN_LEVELS.index("synthetic_pages"):
        out = out[~out["variant_id"].str.startswith("syn-")]
    if keep < TRAIN_LEVELS.index("counterfactual"):
        out = out[out["benign_ids"].str.len() == 0]
    return out


def _predict_all(name: str, fn, splits: tuple[str, ...], mini: bool, context: bool) -> None:
    for split in splits:
        blocks, pages = common.load(split, mini)
        if context:
            blocks = _with_context(blocks, pages)
        common.save_preds(name, split, blocks, fn(blocks), mini)
        log.info("wrote preds %s/%s (%d blocks)", name, split, len(blocks))


# ----------------------------------------------------------------------------- reference models


def run_rules(mini: bool = False) -> None:
    _predict_all("rules", lambda b: rules.score(b["text"]), ("val", "test"), mini, context=False)


def run_zeroshot(key: str, mini: bool = False) -> None:
    from pageguard.models.zeroshot import ZeroShot

    model = ZeroShot(key)
    _predict_all(key, model.predict, ("val", "test"), mini, context=False)


# ------------------------------------------------------------------------------------ baselines


def run_dom_gbt(mini: bool = False, seed: int = 0) -> None:
    cfg = config.load("data")["build"]
    train, _ = common.load("train", mini)
    val, _ = common.load("val", mini)
    frame = common.training_frame(train, cfg["natural_negative_ratio"], seed)
    model = dom_gbt.fit(frame, val, seed)
    _predict_all("dom_gbt", lambda b: dom_gbt.predict(model, b), ("val", "test"), mini, False)


def run_tfidf(
    mini: bool = False,
    use_dom: bool = True,
    level: str = "contextual",
    exclude_technique: str | None = None,
    name: str | None = None,
    seed: int = 0,
) -> str:
    cfg = config.load("data")["build"]
    name = name or ("tfidf_lr" if use_dom else "tfidf_lr_text")
    train, _ = common.load("train", mini)
    train = train_subset(train, level, mini)
    if exclude_technique:  # leave-one-technique-out: drop the technique from injections AND benign
        ins = pd.read_parquet(stage.layer("processed", mini) / "train" / "insertions.parquet")
        drop = set(ins[ins.technique == exclude_technique]["ins_id"])
        hit = train["inj_ids"].map(lambda xs: bool(set(xs) & drop)) | train["benign_ids"].map(
            lambda xs: bool(set(xs) & drop)
        )
        train = train[~hit]
    frame = common.training_frame(train, cfg["natural_negative_ratio"], seed)
    val_blocks, val_pages = common.load("val", mini)
    best = None
    for c in config.load("models/tfidf_lr")["C"]:
        model = TfidfLR(use_dom=use_dom, c=c).fit(frame)
        score = common.selection_score(val_pages, val_blocks, model.predict(val_blocks))
        log.info("%s C=%s val (TPR@5%%, TPR@1%%, block AP)=%s", name, c, score)
        if best is None or score > best[0]:
            best = (score, c, model)
    model = best[2]
    log.info("%s selected C=%s", name, best[1])
    _predict_all(name, model.predict, ("val", "test"), mini, context=False)
    return name


# ------------------------------------------------------------------------------------- PageGuard


def run_deberta(
    cfg: DebertaConfig,
    mini: bool = False,
    level: str = "contextual",
    hard_negatives: pd.DataFrame | None = None,
    name: str | None = None,
    extra_splits: tuple[str, ...] = (),
    splits: tuple[str, ...] = ("val", "test"),
) -> str:
    name = name or cfg.name + (f"_s{cfg.seed}" if cfg.seed else "") + (
        "_hn" if hard_negatives is not None else ""
    )
    train, train_pages = common.load("train", mini)
    train = _with_context(train_subset(train, level, mini), train_pages)
    frame = common.training_frame(train, cfg.neg_ratio, cfg.seed)
    if hard_negatives is not None:
        frame = pd.concat([frame, hard_negatives.assign(label=0)]).sample(
            frac=1.0, random_state=cfg.seed
        )
    val, val_pages = common.load("val", mini)
    val = _with_context(val, val_pages)
    ckpt = common.checkpoint_dir(name)
    best: dict = {"score": None}

    def on_epoch(epoch: int, clf: BlockClassifier) -> None:
        s = common.selection_score(val_pages, val, clf.predict(val))
        log.info("%s epoch %d val (TPR@5%%, TPR@1%%, block AP)=%s", name, epoch, s)
        if best["score"] is None or s > best["score"]:
            best.update(score=s, epoch=epoch)
            clf.save(ckpt)

    clf = BlockClassifier(cfg)
    clf.fit(frame, on_epoch=on_epoch)
    clf = BlockClassifier.load(ckpt)
    log.info("%s best epoch %s (val %s)", name, best.get("epoch"), best["score"])
    tpr5, tpr1, ap = best["score"]
    (ckpt / "val_selection.json").write_text(
        json.dumps(
            {
                "model": name,
                "best_epoch": best["epoch"],
                "val_tpr5": tpr5,
                "val_tpr1": tpr1,
                "val_block_ap": ap,
                **asdict(cfg),
            },
            indent=1,
        )
    )
    _predict_all(name, clf.predict, (*splits, *extra_splits), mini, context=True)
    return name


def run_search(context: str, lane: int = 0, lanes: int = 1, mini: bool = False) -> Path:
    """Grid search (lr x neg_ratio) for one context level, val predictions only.

    Grid points are split over `lanes` processes (point i goes to lane i % lanes); finished points
    are skipped, and every call rewrites results/tables/search_<context>.csv from what exists.
    """
    mcfg = config.load("models/deberta")
    grid = mcfg["search"]
    for i, (lr, neg) in enumerate(itertools.product(grid["lr"], grid["neg_ratio"])):
        name = f"search_{context}_lr{lr:g}_n{neg}"
        if i % lanes != lane or (common.checkpoint_dir(name) / "val_selection.json").exists():
            continue
        train_cfg = {**mcfg["train"], "lr": lr, "neg_ratio": neg, "epochs": grid["epochs"]}
        cfg = DebertaConfig(context=context, max_len=mcfg["max_len"][context], **train_cfg)
        run_deberta(cfg, mini, name=name, splits=("val",))
    rows = [
        json.loads(f.read_text())
        for f in sorted(paths.CHECKPOINTS.glob(f"search_{context}_*/val_selection.json"))
    ]
    out = paths.TABLES / f"search_{context}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    if len(table):
        table = table.sort_values(["val_tpr5", "val_tpr1", "val_block_ap"], ascending=False)
    table.to_csv(out, index=False)
    return out


def mine_hard_negatives(round1: str, k: int, mini: bool = False) -> pd.DataFrame:
    """Top-k hn_pool blocks under the round-1 model, minus blocks the judge calls injections."""
    out = stage.layer("interim", mini) / f"hard_negatives_{round1}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    blocks, pages = common.load("hn_pool", mini)
    blocks = _with_context(blocks, pages)
    blocks["score"] = common.load_scores(round1, "hn_pool", blocks, mini)
    top = blocks.nlargest(k, "score").reset_index(drop=True)
    top["judge_label"] = asyncio.run(
        judge(top["text"].tolist(), "judge", contexts=top["title"].tolist(), tag="judge/hn")
    )
    top.to_parquet(out)
    flagged = top[top.judge_label == 1]
    log.info("mined %d hard negatives; judge flagged %d as real injections", len(top), len(flagged))
    return top[top.judge_label == 0]


def run_pageguard(
    context: str, mini: bool = False, seeds: tuple[int, ...] = (0,), k_hn: int = 2000
) -> list[str]:
    """Round 1 -> hard-negative mining on hn_pool -> round 2, for each seed.

    Runs are named pageguard_<context>_s<seed>[_r1] so they never overwrite the deberta_* runs
    of the context / DOM ablations.
    """
    mcfg = config.load("models/deberta")
    base = DebertaConfig(context=context, max_len=mcfg["max_len"][context], **mcfg["train"])
    names = []
    for seed in seeds:
        cfg = replace(base, seed=seed)
        stem = f"pageguard_{context}_s{seed}"
        r1 = run_deberta(cfg, mini, name=f"{stem}_r1", extra_splits=("hn_pool",))
        hn = mine_hard_negatives(r1, k=50 if mini else k_hn, mini=mini)
        names.append(run_deberta(cfg, mini, hard_negatives=hn, name=stem))
    return names


def predict_saved(names: list[str], splits: tuple[str, ...], mini: bool = False) -> None:
    """Re-score splits with saved PageGuard / DeBERTa checkpoints (e.g. after a test rebuild)."""
    for name in names:
        ckpt = paths.CHECKPOINTS / name
        if not (ckpt / "pageguard_config.json").exists():
            raise FileNotFoundError(f"no checkpoint {ckpt}")
        clf = BlockClassifier.load(ckpt)
        _predict_all(name, clf.predict, splits, mini, context=True)


def latency_frame(n_pages: int = 50, mini: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A fixed sample of test page variants for latency measurement."""
    blocks, pages = common.load("test", mini)
    ids = pages[pages.render_ok].sample(n=min(n_pages, len(pages)), random_state=0)["variant_id"]
    sub = blocks[blocks.variant_id.isin(set(ids))]
    return _with_context(sub, pages), pages[pages.variant_id.isin(set(ids))]
