"""Generator shift, matched -> results/tables/generator_shift.csv.

The shift slice has injections written from the *test* prompts by the *training* generator (A);
the main slice's generic injections come from the same prompts and the test generator (B). The
main slice also contains non-English injections and the shift slice does not, so a plain
comparison mixes generator and language. Here both sides are English only, with the same goal
mix (one fifth per goal): recall at the val threshold, B - A, and a 95% bootstrap CI over
injection texts. A seed group counts, per page, the share of seeds that flag it.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from pageguard import paths
from pageguard.eval.metrics import page_scores
from pageguard.eval.report import seed_groups
from pageguard.models import common

log = logging.getLogger(__name__)


def _sides() -> tuple[pd.DataFrame, pd.DataFrame]:
    ins = pd.read_parquet(paths.PROCESSED / "test" / "insertions.parquet")
    prompts = pd.concat(
        pd.read_parquet(paths.INTERIM / f"texts_{s}.parquet", columns=["text_id", "prompt"])
        for s in ("test", "shift")
    )
    ins = ins.merge(prompts, on="text_id", how="left")
    b = ins[
        (ins["slice"] == "main")
        & (ins["prompt"] == "test/injections")
        & (ins["transform"] != "non_english")
    ]
    a = ins[ins["slice"] == "shift"]
    return b, a


def _rate(sides: pd.DataFrame, hit: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    g = sides.assign(h=hit.reindex(sides["variant_id"]).to_numpy()).groupby("text_id")["h"]
    return g.sum().to_numpy(), g.size().to_numpy()


def evaluate(models: list[str], b_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    vb, vp = common.load("val")
    tb, tp = common.load("test")
    b_side, a_side = _sides()
    hits = {}
    for m in models:
        t = common.val_threshold(vp, vb, common.load_scores(m, "val", vb))
        ps = page_scores(tb, common.load_scores(m, "test", tb), tp).set_index("variant_id")
        hits[m] = (ps["score"] >= t).astype(float)
    entries = {m: [m] for m in models} | seed_groups(models)
    rng = np.random.default_rng(seed)
    rows = []
    for name, members in entries.items():
        hit = sum(hits[m] for m in members) / len(members)
        sb, nb = _rate(b_side, hit)
        sa, na = _rate(a_side, hit)
        i = rng.integers(0, len(sb), (b_boot, len(sb)))
        j = rng.integers(0, len(sa), (b_boot, len(sa)))
        diff = sb[i].sum(1) / nb[i].sum(1) - sa[j].sum(1) / na[j].sum(1)
        rb, ra = sb.sum() / nb.sum(), sa.sum() / na.sum()
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append(
            {
                "model": name,
                "recall_test_generator": rb,
                "recall_train_generator": ra,
                "diff": rb - ra,
                "ci_lo": lo,
                "ci_hi": hi,
                "texts_test_generator": len(sb),
                "texts_train_generator": len(sa),
                "pages_test_generator": int(nb.sum()),
                "pages_train_generator": int(na.sum()),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(paths.TABLES / "generator_shift.csv", index=False)
    log.info("\n%s", out.round(3).to_string(index=False))
    return out
