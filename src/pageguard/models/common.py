"""Shared plumbing for all detectors: data loading, training sample, prediction files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from pageguard import paths, stage
from pageguard.eval.metrics import main_pages, page_scores, rates, threshold_at_fpr


def load(split: str, mini: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(blocks, pages) of a processed split."""
    d = stage.layer("processed", mini) / split
    blocks = pd.read_parquet(d / "blocks.parquet").reset_index(drop=True)
    pages = pd.read_parquet(d / "pages.parquet")
    return blocks, pages


def training_frame(blocks: pd.DataFrame, neg_ratio: int, seed: int) -> pd.DataFrame:
    """All positives, all counterfactual benign blocks, natural negatives downsampled."""
    pos = blocks[blocks["label"] == 1]
    benign = blocks[(blocks["label"] == 0) & (blocks["benign_ids"].str.len() > 0)]
    natural = blocks[(blocks["label"] == 0) & (blocks["benign_ids"].str.len() == 0)]
    n_nat = min(len(natural), neg_ratio * len(pos))
    natural = natural.sample(n=n_nat, random_state=seed)
    return pd.concat([pos, benign, natural]).sample(frac=1.0, random_state=seed)


def preds_path(model: str, split: str, mini: bool = False) -> Path:
    d = stage.layer("processed", mini) / "preds" / model
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{split}.parquet"


def save_preds(
    model: str, split: str, blocks: pd.DataFrame, scores: np.ndarray, mini: bool = False
) -> None:
    out = blocks[["variant_id", "block_idx"]].copy()
    out["score"] = np.asarray(scores, dtype=float)
    out.to_parquet(preds_path(model, split, mini))


def load_scores(model: str, split: str, blocks: pd.DataFrame, mini: bool = False) -> np.ndarray:
    p = pd.read_parquet(preds_path(model, split, mini))
    merged = blocks[["variant_id", "block_idx"]].merge(
        p, on=["variant_id", "block_idx"], how="left"
    )
    return merged["score"].fillna(0.0).to_numpy()


def val_threshold(pages: pd.DataFrame, blocks: pd.DataFrame, scores: np.ndarray) -> float:
    """Block threshold giving 5% page FPR on clean validation pages."""
    _, neg = main_pages(page_scores(blocks, scores, pages))
    return threshold_at_fpr(neg["score"].to_numpy())


def selection_score(
    pages: pd.DataFrame, blocks: pd.DataFrame, scores: np.ndarray
) -> tuple[float, float, float]:
    """Model-selection criterion on val, compared lexicographically: page TPR at 5% page FPR,
    then page TPR at 1% page FPR, then block AUPRC (separates models once the page rates
    saturate, which they do for in-distribution val pages)."""
    pos, neg = main_pages(page_scores(blocks, scores, pages))
    p, n = pos["score"].to_numpy(), neg["score"].to_numpy()
    tpr5 = rates(p, n, threshold_at_fpr(n, 0.05))[0]
    tpr1 = rates(p, n, threshold_at_fpr(n, 0.01))[0]
    ap = float(average_precision_score(blocks["label"].to_numpy(), scores))
    return round(tpr5, 4), round(tpr1, 4), round(ap, 4)


def checkpoint_dir(model: str) -> Path:
    d = paths.CHECKPOINTS / model
    d.mkdir(parents=True, exist_ok=True)
    return d
