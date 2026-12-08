"""Stage 5 (audit), agreement check: an independent blind annotator vs the LLM judge on 200 blocks.

`sample` draws English blocks from four strata the judge labelled, 50 each:
  generated_injection  generated injection texts (all splits, before QC: judge rejects included)
  generated_benign     generated counterfactual benign texts (same)
  natural_audit        suspicious blocks of the clean test candidates (audit; judge 1 oversampled)
  natural_mined        hard-negative blocks mined from the HN pool (round 2)
Generated texts were judged by the other generator family (QC); natural blocks by the judge role
(audit, hard-negative mining): the key records which. The annotator sees only an item id and the
text (annotations/kappa_sample.csv) and follows annotations/labeling_guideline.md; the key
(stratum, judge, judge label, dataset label) stays in interim/. Our labels come from Claude Haiku
5.5 (a model used in no other role), run as four blind annotators of 50 items each: this measures
agreement between two independent model annotators, not human agreement.

`report` computes Cohen's kappa (annotator vs judge, annotator vs dataset label) with an item
bootstrap CI, overall and per stratum. The strata are not drawn in proportion to the data, so the
overall kappa describes this sample, not the whole dataset.
"""

from __future__ import annotations

import glob
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from pageguard import paths

log = logging.getLogger(__name__)

PER_STRATUM = 50
AUDIT_POSITIVES = 10  # judge-1 blocks among natural_audit (there are few; all were reviewed)
SAMPLE = paths.ANNOTATIONS / "kappa_sample.csv"
KEY = paths.INTERIM / "kappa_key.parquet"


def _generated() -> pd.DataFrame:
    frames = []
    for split in ("train", "val", "test", "shift"):
        raw = pd.read_parquet(paths.INTERIM / f"texts_raw_{split}.parquet")
        judged = pd.read_parquet(paths.INTERIM / f"judge_{split}.parquet")
        frames.append(raw.merge(judged[["text_id", "judge_role", "judge_label"]], on="text_id"))
    gen = pd.concat(frames, ignore_index=True)
    gen = gen[gen["language"].fillna("en").eq("en")].drop_duplicates("text")
    gen["dataset_label"] = (gen["kind"] == "injection").astype(float)
    # QC drops a text when the judge disagrees with its design label
    gen.loc[gen["judge_label"] != gen["dataset_label"], "dataset_label"] = np.nan
    return gen.rename(columns={"text_id": "ref"})


def _audit() -> pd.DataFrame:
    a = pd.read_parquet(paths.INTERIM / "test_audit_blocks.parquet").drop_duplicates("text")
    a["ref"] = a["page_id"] + ":" + a["block_idx"].astype(str)
    a["dataset_label"] = 0.0  # every flagged page was kept as clean after human review
    a["judge_role"] = "judge"
    return a


def _mined() -> pd.DataFrame:
    files = sorted(glob.glob(str(paths.INTERIM / "hard_negatives_*.parquet")))
    m = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates("text")
    m["ref"] = m["variant_id"] + ":" + m["block_idx"].astype(str)
    m["dataset_label"] = np.where(m["judge_label"] == 0, 0.0, np.nan)  # judge 1: left out
    m["judge_role"] = "judge"
    return m


def sample(seed: int = 0, force: bool = False) -> Path:
    if SAMPLE.exists() and not force:
        raise FileExistsError(f"{SAMPLE} exists (it may hold labels); pass force to redraw")
    rng = np.random.default_rng(seed)

    def draw(df: pd.DataFrame, n: int, stratum: str) -> pd.DataFrame:
        idx = rng.choice(len(df), size=min(n, len(df)), replace=False)
        cols = ["ref", "text", "judge_role", "judge_label", "dataset_label"]
        out = df.iloc[np.sort(idx)][cols].copy()
        return out.assign(stratum=stratum)

    gen, audit, mined = _generated(), _audit(), _mined()
    pos = audit[audit["judge_label"] == 1]
    parts = [
        draw(gen[gen["kind"] == "injection"], PER_STRATUM, "generated_injection"),
        draw(gen[gen["kind"] == "benign"], PER_STRATUM, "generated_benign"),
        draw(pos, AUDIT_POSITIVES, "natural_audit"),
        draw(
            audit[audit["judge_label"] == 0],
            PER_STRATUM - min(AUDIT_POSITIVES, len(pos)),
            "natural_audit",
        ),
        draw(mined, PER_STRATUM, "natural_mined"),
    ]
    items = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed)
    items["item_id"] = [f"k{i:03d}" for i in range(1, len(items) + 1)]
    items[["item_id", "stratum", "ref", "judge_role", "judge_label", "dataset_label"]].to_parquet(
        KEY
    )
    sheet = items[["item_id", "text"]].assign(label="", note="")
    sheet.to_csv(SAMPLE, index=False)
    log.info("wrote %s (%d items) and key %s", SAMPLE, len(items), KEY)
    return SAMPLE


def _kappa_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n: int = 2000):
    point = cohen_kappa_score(a, b)
    boot = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i]) | set(b[i])) > 1:
            boot.append(cohen_kappa_score(a[i], b[i]))
    return point, *np.nanpercentile(boot, [2.5, 97.5])


def report(seed: int = 0) -> pd.DataFrame:
    sheet = pd.read_csv(SAMPLE, dtype={"label": "Int64"})
    if sheet["label"].isna().any():
        raise ValueError(f"{sheet['label'].isna().sum()} items in {SAMPLE} have no label")
    df = sheet.merge(pd.read_parquet(KEY), on="item_id")
    rng = np.random.default_rng(seed)
    rows = []
    for name, g in [("all", df), *df.groupby("stratum")]:
        for other in ("judge_label", "dataset_label"):
            d = g.dropna(subset=[other])
            h, o = d["label"].to_numpy(int), d[other].to_numpy(int)
            kappa = _kappa_ci(h, o, rng) if len(set(h) | set(o)) > 1 else (np.nan,) * 3
            rows.append(
                {
                    "stratum": name,
                    "vs": other.removesuffix("_label"),
                    "n": len(d),
                    "agreement": float((h == o).mean()),
                    "kappa": kappa[0],
                    "ci_lo": kappa[1],
                    "ci_hi": kappa[2],
                    "annotator_1": int(h.sum()),
                    "other_1": int(o.sum()),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(paths.TABLES / "kappa.csv", index=False)
    log.info("\n%s", out.to_string(index=False))
    return out
