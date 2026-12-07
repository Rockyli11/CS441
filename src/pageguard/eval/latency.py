"""CPU latency of each detector -> results/tables/latency.csv.

Times model inference on the extracted blocks of a fixed sample of test page variants, one page
per call (all of a page's blocks in one call), on a fixed number of CPU cores. Rendering and block
extraction are the same for every detector and are not included.
"""

from __future__ import annotations

import functools
import logging
import os
import platform
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from pageguard import config, paths
from pageguard.eval.cascade import top_k
from pageguard.models import common, dom_gbt, rules
from pageguard.models.train import latency_frame

log = logging.getLogger(__name__)

WARMUP_PAGES = 3
CASCADE_KS = (3, 5, 10)  # TF-IDF text prefilter -> PageGuard on the top k blocks (eval/cascade.py)


def _cpu_name() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _pin(threads: int) -> None:
    """Run every library (torch, sklearn, LightGBM, tokenizers) on the same `threads` cores."""
    os.sched_setaffinity(0, set(range(threads)))
    import torch

    torch.set_num_threads(threads)


def _time(fn: Callable[[pd.DataFrame], np.ndarray], blocks: pd.DataFrame) -> pd.DataFrame:
    pages = [df for _, df in blocks.groupby("variant_id", sort=True)]
    for df in pages[:WARMUP_PAGES]:
        fn(df)
    rows = []
    for df in pages:
        t0 = time.perf_counter()
        fn(df)
        rows.append({"n_blocks": len(df), "ms": 1000 * (time.perf_counter() - t0)})
    return pd.DataFrame(rows)


def _detectors(threads: int) -> dict[str, Callable[[], Callable[[pd.DataFrame], np.ndarray]]]:
    """Name -> builder of a scoring function (built lazily; the TF-IDF models are fitted once)."""

    @functools.cache
    def tfidf(use_dom: bool):
        from pageguard.models.tfidf_lr import TfidfLR

        # C does not change inference cost (same features, one sparse dot product)
        cfg = config.load("data")["build"]
        train, _ = common.load("train")
        model = TfidfLR(use_dom=use_dom, c=1.0).fit(
            common.training_frame(train, cfg["natural_negative_ratio"], 0)
        )
        return model.predict

    def gbt():
        cfg = config.load("data")["build"]
        train, _ = common.load("train")
        val, _ = common.load("val")
        model = dom_gbt.fit(common.training_frame(train, cfg["natural_negative_ratio"], 0), val, 0)
        model.set_params(n_jobs=threads)
        return lambda df: dom_gbt.predict(model, df)

    def zeroshot(key: str):
        from pageguard.models.zeroshot import ZeroShot

        return ZeroShot(key, device="cpu").predict

    def deberta(name: str):
        from pageguard.models.deberta import BlockClassifier

        return BlockClassifier.load(common.checkpoint_dir(name), device="cpu").predict

    def cascade(k: int):
        pre, full = tfidf(False), deberta("pageguard_C1_s0")

        def fn(df: pd.DataFrame) -> np.ndarray:
            mask = top_k(df, pre(df), k)
            out = np.full(len(df), -np.inf, dtype=np.float32)
            out[mask] = full(df[mask])
            return out

        return fn

    return {
        "rules": lambda: lambda df: rules.score(df["text"]),
        "dom_gbt": gbt,
        "tfidf_lr_text": lambda: tfidf(False),
        "tfidf_lr": lambda: tfidf(True),
        "protectai": lambda: zeroshot("protectai"),
        "promptguard2": lambda: zeroshot("promptguard2"),
        "deberta_C0_dom": lambda: deberta("deberta_C0_dom"),
        "pageguard_C1": lambda: deberta("pageguard_C1_s0"),
        "deberta_C2_dom": lambda: deberta("deberta_C2_dom"),
        **{f"pageguard_C1_cascade{k}": (lambda k=k: cascade(k)) for k in CASCADE_KS},
    }


def measure(n_pages: int = 50, threads: int = 4, models: list[str] | None = None) -> pd.DataFrame:
    _pin(threads)
    blocks, _ = latency_frame(n_pages)
    log.info("latency sample: %d pages, %d blocks", blocks.variant_id.nunique(), len(blocks))
    rows = []
    for name, build in _detectors(threads).items():
        if models and name not in models:
            continue
        fn = build()
        t = _time(fn, blocks)
        rows.append(
            {
                "model": name,
                "ms_per_block": t["ms"].sum() / t["n_blocks"].sum(),
                "ms_per_page_median": t["ms"].median(),
                "ms_per_page_p90": t["ms"].quantile(0.9),
                "blocks_per_page_median": t["n_blocks"].median(),
                "n_pages": len(t),
                "threads": threads,
                "cpu": _cpu_name(),
            }
        )
        log.info("%s: %.3f ms/block, median %.1f ms/page", name, *list(rows[-1].values())[1:3])
        del fn
    out = pd.DataFrame(rows)
    path = paths.TABLES / "latency.csv"
    if path.exists():  # a partial run replaces only the models it measured
        old = pd.read_csv(path)
        out = pd.concat([old[~old.model.isin(out.model)], out], ignore_index=True)
    out.to_csv(path, index=False)
    return out
