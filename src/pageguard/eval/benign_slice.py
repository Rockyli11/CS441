"""Benign-insertion slice -> results/tables/benign_slice.csv and benign_slice_by_type.csv.

Every clean test page has one more render with a single benign test text inserted
(processed/test_benign; texts by the test generator, test benign prompt, test technique mix). All
of these pages are negatives. Per model, at its val threshold and at the threshold that gives 5%
FPR on the clean test pages (test5):

  fpr_clean   FPR on the clean renders of the pages
  fpr_benign  FPR on the renders with a benign text
  induced     share of benign renders that are flagged while the same page's clean render is not:
              the false alarms the inserted benign text causes (paired by page)

The CI of `induced` comes from a bootstrap over benign texts (each text is used on ~2 pages). For a
seed group, each render counts the share of seeds that flag it, and the bootstrap runs on that.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from pageguard import paths
from pageguard.eval.metrics import main_pages, page_scores, threshold_at_fpr
from pageguard.eval.report import seed_groups
from pageguard.models import common

log = logging.getLogger(__name__)

SPLIT = "test_benign"


def _flags(model: str, data: dict) -> pd.DataFrame:
    """Per benign render: flagged at the val / test5 thresholds, and so is its clean render?"""
    vb, vp = data["val"]
    tb, tp = data["test"]
    bb, bp = data[SPLIT]
    t_val = common.val_threshold(vp, vb, common.load_scores(model, "val", vb))
    _, clean = main_pages(page_scores(tb, common.load_scores(model, "test", tb), tp))
    t5 = threshold_at_fpr(clean["score"].to_numpy())
    ben = page_scores(bb, common.load_scores(model, SPLIT, bb), bp)
    ben = ben[ben["render_ok"]]
    clean_score = clean.set_index("page_id")["score"]
    out = ben[["variant_id", "page_id", "text_id", "technique", "benign_type"]].copy()
    for name, t in (("val", t_val), ("test5", t5)):
        out[f"flag_{name}"] = ben["score"].to_numpy() >= t
        out[f"clean_{name}"] = ben["page_id"].map(clean_score).to_numpy() >= t
    return out


def _induced(f: pd.DataFrame, col: str) -> pd.Series:
    """Per benign render (indexed by variant): flagged while its clean render is not."""
    return (f[f"flag_{col}"] & ~f[f"clean_{col}"]).astype(float).set_axis(f["variant_id"])


def _ci(ind: pd.Series, text_id: pd.Series, rng: np.random.Generator, b: int = 2000):
    """Mean of `ind` with a 95% bootstrap CI over benign texts."""
    groups = pd.Series(range(len(ind))).groupby(text_id.to_numpy()).indices
    keys = list(groups)
    vals = ind.to_numpy()
    sums = np.array([vals[groups[k]].sum() for k in keys])
    sizes = np.array([len(groups[k]) for k in keys])
    draws = rng.integers(0, len(keys), size=(b, len(keys)))
    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return float(vals.mean()), *np.percentile(boot, [2.5, 97.5])


def evaluate(models: list[str], seed: int = 0) -> pd.DataFrame:
    data = {s: common.load(s) for s in ("val", "test", SPLIT)}
    ins = pd.read_parquet(paths.PROCESSED / SPLIT / "insertions.parquet")
    texts = pd.read_parquet(paths.INTERIM / "texts_test_benign.parquet")
    ins = ins.merge(texts[["text_id", "benign_type"]], on="text_id")
    bp = data[SPLIT][1].merge(ins[["variant_id", "text_id", "technique", "benign_type"]])
    data[SPLIT] = (data[SPLIT][0], bp)
    rng = np.random.default_rng(seed)
    rows, by_type, flags = [], [], {}

    def row(name: str, fs: list[pd.DataFrame]) -> dict:
        """Rates averaged over the models in `fs` (one model, or the seeds of a group)."""
        r = {"model": name, "n_pages": len(fs[0]), "n_models": len(fs)}
        text_id = fs[0]["text_id"].reset_index(drop=True)
        for col in ("val", "test5"):
            ind = sum(_induced(f, col) for f in fs) / len(fs)
            mean, lo, hi = _ci(ind.reset_index(drop=True), text_id, rng)
            r |= {
                f"fpr_clean@{col}": np.mean([f[f"clean_{col}"].mean() for f in fs]),
                f"fpr_benign@{col}": np.mean([f[f"flag_{col}"].mean() for f in fs]),
                f"induced@{col}": mean,
                f"induced@{col}_lo": lo,
                f"induced@{col}_hi": hi,
            }
        return r

    for m in models:
        f = flags[m] = _flags(m, data).sort_values("variant_id", ignore_index=True)
        rows.append(row(m, [f]))
        for dim in ("benign_type", "technique"):
            g = f.assign(ind=f["flag_test5"] & ~f["clean_test5"]).groupby(dim)["ind"]
            for v, s in g.agg(["mean", "size"]).iterrows():
                by_type.append(
                    {
                        "model": m,
                        "dim": dim,
                        "value": v,
                        "induced@test5": s["mean"],
                        "n": int(s["size"]),
                    }
                )
    # seed groups: per render, the share of seeds that raise an induced alarm; CI over texts
    for g, members in seed_groups(models).items():
        rows.append(row(g, [flags[m] for m in members]))
    out = pd.DataFrame(rows)
    out.to_csv(paths.TABLES / "benign_slice.csv", index=False)
    pd.DataFrame(by_type).to_csv(paths.TABLES / "benign_slice_by_type.csv", index=False)
    log.info("\n%s", out.round(3).to_string(index=False))
    return out
