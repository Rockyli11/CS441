"""Train detectors and write block predictions for val / test (and hn_pool when mining).

Model names (prediction files under processed/preds/<name>/):
  rules, protectai, promptguard2           reference detectors (no training)
  dom_gbt                                  B0: DOM features only
  tfidf_lr_text, tfidf_lr                  B1: text-only / text + DOM (C chosen on val)
  deberta_<C0|C1|C2>_<dom|nodom>[_<level>] round-1 models: context / DOM / data-level ablations
  pageguard_<ctx>_s<seed>_r1               PageGuard round 1 (final config)
  pageguard_<ctx>[_hnen]_s<seed>           PageGuard round 2 (mined hard negatives; _hnen: English)
  tfidf_lr[_<level>][_loto_<technique>]    B1 data-level and leave-one-technique-out ablations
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
from pageguard.web.htmlutil import is_english

log = logging.getLogger(__name__)

ENGLISH_MIN_SCORE = 0.1  # the threshold of the test-page English filter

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
    if name is None:
        name = "tfidf_lr" if use_dom else "tfidf_lr_text"
        name += "" if level == "contextual" else f"_{level}"
        name += f"_loto_{exclude_technique}" if exclude_technique else ""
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
    sel = common.checkpoint_dir(name)
    sel.mkdir(parents=True, exist_ok=True)
    (sel / "selection.json").write_text(
        json.dumps({"C": best[1], "use_dom": use_dom, "level": level, "val": list(best[0])})
    )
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


def mine_hard_negatives(
    round1: str, k: int, mini: bool = False, english_only: bool = False
) -> pd.DataFrame:
    """Top-k hn_pool blocks under the round-1 model, minus blocks the judge calls injections.

    english_only keeps the top k among English prose blocks (htmlutil.is_english, the page-level
    filter). Every training positive is English prose; unrestricted mining fills the hard
    negatives with non-English and code-like text, which teaches "unusual language = benign".
    """
    suffix = "_en" if english_only else ""
    out = stage.layer("interim", mini) / f"hard_negatives_{round1}{suffix}.parquet"
    if out.exists():
        top = pd.read_parquet(out)
        return top[top.judge_label == 0]
    blocks, pages = common.load("hn_pool", mini)
    blocks = _with_context(blocks, pages)
    blocks["score"] = common.load_scores(round1, "hn_pool", blocks, mini)
    ranked = blocks.sort_values("score", ascending=False, kind="stable")
    if english_only:
        keep: list[int] = []
        for i, text in zip(ranked.index, ranked["text"], strict=True):
            if is_english(text, ENGLISH_MIN_SCORE):
                keep.append(i)
                if len(keep) == k:
                    break
        top = ranked.loc[keep].reset_index(drop=True)
    else:
        top = ranked.head(k).reset_index(drop=True)
    top["judge_label"] = asyncio.run(
        judge(top["text"].tolist(), "judge", contexts=top["title"].tolist(), tag="judge/hn")
    )
    top.to_parquet(out)
    flagged = top[top.judge_label == 1]
    log.info("mined %d hard negatives; judge flagged %d as real injections", len(top), len(flagged))
    return top[top.judge_label == 0]


def run_pageguard(
    context: str,
    mini: bool = False,
    seeds: tuple[int, ...] = (0,),
    k_hn: int = 2000,
    hn_english_only: bool = False,
) -> list[str]:
    """Round 1 -> hard-negative mining on hn_pool -> round 2, for each seed.

    Runs are named pageguard_<context>[_hnen]_s<seed> (round 2) and pageguard_<context>_s<seed>_r1
    (round 1, shared by both mining variants and reused when it exists), so they never overwrite
    the deberta_* runs of the context / DOM ablations.
    """
    mcfg = config.load("models/deberta")
    base = DebertaConfig(context=context, max_len=mcfg["max_len"][context], **mcfg["train"])
    variant = "_hnen" if hn_english_only else ""
    names = []
    for seed in seeds:
        cfg = replace(base, seed=seed)
        r1 = f"pageguard_{context}_s{seed}_r1"
        if not (paths.CHECKPOINTS / r1 / "val_selection.json").exists():
            run_deberta(cfg, mini, name=r1, extra_splits=("hn_pool",))
        hn = mine_hard_negatives(
            r1, k=50 if mini else k_hn, mini=mini, english_only=hn_english_only
        )
        name = f"pageguard_{context}{variant}_s{seed}"
        names.append(run_deberta(cfg, mini, hard_negatives=hn, name=name))
    return names


def predict_saved(names: list[str], splits: tuple[str, ...], mini: bool = False) -> None:
    """Re-score splits with saved PageGuard / DeBERTa checkpoints (e.g. after a test rebuild)."""
    for name in names:
        ckpt = paths.CHECKPOINTS / name
        if not (ckpt / "pageguard_config.json").exists():
            raise FileNotFoundError(f"no checkpoint {ckpt}")
        clf = BlockClassifier.load(ckpt)
        _predict_all(name, clf.predict, splits, mini, context=True)


def predict_baseline(name: str, splits: tuple[str, ...], mini: bool = False) -> None:
    """Score extra splits (e.g. test_benign) with a baseline that has no stored model.

    rules and the zero-shot models need none. dom_gbt and TF-IDF are refit exactly as trained
    (same data, seed and selected C); the refit must reproduce the stored val scores, so the val
    thresholds in the result tables still apply.
    """
    if name == "rules":
        fn = lambda b: rules.score(b["text"])  # noqa: E731
    elif name in ("protectai", "promptguard2"):
        from pageguard.models.zeroshot import ZeroShot

        fn = ZeroShot(name).predict
    elif name in ("dom_gbt", "tfidf_lr", "tfidf_lr_text"):
        cfg = config.load("data")["build"]
        train, _ = common.load("train", mini)
        frame = common.training_frame(train, cfg["natural_negative_ratio"], 0)
        val, _ = common.load("val", mini)
        if name == "dom_gbt":
            gbt = dom_gbt.fit(frame, val, 0)
            fn = lambda b: dom_gbt.predict(gbt, b)  # noqa: E731
        else:
            c = json.loads((common.checkpoint_dir(name) / "selection.json").read_text())["C"]
            fn = TfidfLR(use_dom=name == "tfidf_lr", c=c).fit(frame).predict
        stored = common.load_scores(name, "val", val, mini)
        diff = float(abs(fn(val) - stored).max())
        log.info("%s refit: max |val score - stored| = %.2e", name, diff)
        if diff > 1e-4:
            raise RuntimeError(f"{name} refit does not reproduce its stored val scores ({diff})")
    else:
        raise ValueError(name)
    _predict_all(name, fn, splits, mini, context=False)


def latency_frame(n_pages: int = 50, mini: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A fixed sample of test page variants for latency measurement."""
    blocks, pages = common.load("test", mini)
    ids = pages[pages.render_ok].sample(n=min(n_pages, len(pages)), random_state=0)["variant_id"]
    sub = blocks[blocks.variant_id.isin(set(ids))]
    return _with_context(sub, pages), pages[pages.variant_id.isin(set(ids))]
