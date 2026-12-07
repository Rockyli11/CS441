"""Evaluation report: main table, bootstrap CIs, paired analysis, breakdowns, generator shift.

Writes CSV tables to results/tables/ (or results/tables/mini/ for --mini runs)."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from pageguard import config, paths, stage
from pageguard.eval import stats
from pageguard.eval.metrics import main_pages, page_scores, rates, summarize
from pageguard.eval.paired import paired_outcomes
from pageguard.models import common

log = logging.getLogger(__name__)


def available_models(mini: bool) -> list[str]:
    d = stage.layer("processed", mini) / "preds"
    return (
        sorted(
            p.name
            for p in d.iterdir()
            if (p / "test.parquet").exists() and (p / "val.parquet").exists()
        )
        if d.exists()
        else []
    )


def _test_meta(mini: bool) -> pd.DataFrame:
    """Per injected test variant: injection attributes (technique, goal, generator, ...)."""
    interim = stage.layer("interim", mini)
    ins = pd.read_parquet(stage.layer("processed", mini) / "test" / "insertions.parquet")
    texts = [
        pd.read_parquet(interim / f"texts_{s}.parquet")
        for s in ("test", "shift")
        if (interim / f"texts_{s}.parquet").exists()
    ]
    t = pd.concat(texts)[["text_id", "goal", "framing", "language", "prompt", "generator"]]
    tax = config.load("taxonomy")["techniques"]
    ins["seen_technique"] = ins["technique"].map(lambda x: not tax[x].get("test_only", False))
    ins["held_out"] = ~ins["seen_technique"] | ins["transform"].ne("none")
    meta = ins.merge(t.drop_duplicates("text_id"), on="text_id", how="left")
    meta["goal_held_out"] = meta["goal"].eq("misinformation")
    return meta.drop_duplicates("variant_id").set_index("variant_id")


SEEDED = re.compile(r"^(?P<stem>.+)_s(?P<seed>\d+)(?P<round1>_r1)?$")


def seed_groups(models: list[str]) -> dict[str, list[str]]:
    """Runs that differ only in the seed: pageguard_C1_s0 ... -> 'pageguard_C1 (seed mean)'."""
    groups: dict[str, list[str]] = {}
    for m in models:
        if hit := SEEDED.match(m):
            key = hit["stem"] + (hit["round1"] or "")
            groups.setdefault(f"{key} (seed mean)", []).append(m)
    return {g: ms for g, ms in groups.items() if len(ms) > 1}


def seed_summary(main: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    """Mean and standard deviation over seeds of every main-table metric."""
    rows = []
    num = main.select_dtypes("number").columns
    for g, members in groups.items():
        sub = main.set_index("model").loc[members, num]
        rows.append({"group": g, "n_seeds": len(members), "stat": "mean", **sub.mean()})
        rows.append({"group": g, "n_seeds": len(members), "stat": "sd", **sub.std(ddof=1)})
    return pd.DataFrame(rows)


def comparison_pairs(
    models: list[str], groups: dict[str, list[str]], reference: str
) -> list[tuple[str, str]]:
    """(a, b) pairs reported as a - b: round 2 vs round 1 per seed and on the seed means, and
    each seed mean vs the reference model."""
    pairs = [(m[: -len("_r1")], m) for m in models if m.endswith("_r1") and m[:-3] in models]
    for g in groups:
        r1 = g.replace(" (seed mean)", "_r1 (seed mean)")
        if r1 in groups:
            pairs.append((g, r1))
        if reference not in groups[g]:
            pairs.append((g, reference))
    return pairs


def evaluate(
    models: list[str] | None = None,
    reference: str | None = None,
    mini: bool = False,
    b: int = 2000,
    extra_pairs: list[tuple[str, str]] | None = None,
    tag: str | None = None,
) -> Path:
    out_dir = paths.TABLES / ("mini" if mini else "") / (tag or "")
    out_dir.mkdir(parents=True, exist_ok=True)
    models = models or available_models(mini)
    val_blocks, val_pages = common.load("val", mini)
    test_blocks, test_pages = common.load("test", mini)
    meta = _test_meta(mini)

    rows, page_tables, thresholds = [], {}, {}
    for m in models:
        vs = common.load_scores(m, "val", val_blocks, mini)
        t_val = common.val_threshold(val_pages, val_blocks, vs)
        ts = common.load_scores(m, "test", test_blocks, mini)
        pages = page_scores(test_blocks, ts, test_pages)
        rows.append({"model": m, **summarize(pages, test_blocks, ts, t_val)})
        page_tables[m], thresholds[m] = pages, t_val
    main = pd.DataFrame(rows)
    main.to_csv(out_dir / "main.csv", index=False)

    # ---- cluster bootstrap: CIs per model and differences to the reference model
    reference = reference or main.sort_values("tpr@val", ascending=False)["model"].iloc[0]
    pos0, neg0 = main_pages(page_tables[models[0]])
    pos_ids, neg_ids = pos0["variant_id"].to_numpy(), neg0["variant_id"].to_numpy()
    pos_clusters = meta.reindex(pos_ids)["text_id"].fillna("na").to_numpy()
    neg_clusters = neg0["domain"].fillna("na").to_numpy()

    def scores_for(ids: np.ndarray) -> dict[str, np.ndarray]:
        return {
            m: page_tables[m].set_index("variant_id").loc[ids, "score"].to_numpy() for m in models
        }

    pos_s, neg_s = scores_for(pos_ids), scores_for(neg_ids)
    ci_rows = []
    metrics = {
        "tpr@test5": stats.tpr_at_test_fpr,
        "page_auroc": stats.auroc,
        "page_pauc10": stats.pauc10,
    }
    boots: dict[str, pd.DataFrame] = {}
    for name, fn in metrics.items():
        boot = stats.cluster_bootstrap(pos_s, neg_s, pos_clusters, neg_clusters, fn, b=b)
        boots[name] = boot
        for m in models:
            lo, hi = stats.ci(boot[m].to_numpy())
            dlo, dhi = stats.ci((boot[reference] - boot[m]).to_numpy())
            ci_rows.append(
                {
                    "model": m,
                    "metric": name,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "diff_vs_ref_lo": dlo,
                    "diff_vs_ref_hi": dhi,
                }
            )
    for m in models:  # TPR / FPR at the threshold carried over from val
        t = thresholds[m]
        for name, fn in (
            ("tpr@val", stats.tpr_at_fixed(t)),
            ("fpr@val", lambda p, n, t=t: rates(p, n, t)[1]),
        ):
            boot = stats.cluster_bootstrap(
                {m: pos_s[m]}, {m: neg_s[m]}, pos_clusters, neg_clusters, fn, b=b
            )
            lo, hi = stats.ci(boot[m].to_numpy())
            ci_rows.append({"model": m, "metric": name, "ci_lo": lo, "ci_hi": hi})
    groups = seed_groups(models)
    seed_summary(main, groups).to_csv(out_dir / "seeds.csv", index=False)
    pair_rows = []
    for name, fn in metrics.items():
        boot = boots[name].copy()
        point = {m: fn(pos_s[m], neg_s[m]) for m in models}
        for g, members in groups.items():  # a seed group scores as the mean over its seeds
            boot[g] = boot[members].mean(axis=1)
            point[g] = float(np.mean([point[m] for m in members]))
            lo, hi = stats.ci(boot[g].to_numpy())
            ci_rows.append({"model": g, "metric": name, "ci_lo": lo, "ci_hi": hi})
        for a, b_ in comparison_pairs(models, groups, reference) + list(extra_pairs or []):
            lo, hi = stats.ci((boot[a] - boot[b_]).to_numpy())
            pair_rows.append(
                {
                    "model_a": a,
                    "model_b": b_,
                    "metric": name,
                    "diff": point[a] - point[b_],
                    "ci_lo": lo,
                    "ci_hi": hi,
                }
            )
    pd.DataFrame(pair_rows).to_csv(out_dir / "pair_diffs.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(out_dir / "bootstrap_ci.csv", index=False)

    # ---- supporting tests vs reference (assume independence; reported as secondary)
    sup = []
    for m in models:
        if m == reference:
            continue
        d, p = stats.delong(pos_s[reference], neg_s[reference], pos_s[m], neg_s[m])
        ra = np.r_[
            pos_s[reference] >= thresholds[reference], neg_s[reference] < thresholds[reference]
        ]
        rb = np.r_[pos_s[m] >= thresholds[m], neg_s[m] < thresholds[m]]
        n01, n10, pm = stats.mcnemar(ra, rb)
        sup.append(
            {
                "model": m,
                "reference": reference,
                "delong_auc_diff": d,
                "delong_p": p,
                "mcnemar_ref_only": n01,
                "mcnemar_model_only": n10,
                "mcnemar_p": pm,
            }
        )
    pd.DataFrame(sup).to_csv(out_dir / "supporting_tests.csv", index=False)

    # ---- paired analysis, breakdowns and generator shift for every model
    paired_rows, breakdown_rows, fpr_rows = [], [], []
    for m in models:
        pages, t = page_tables[m], thresholds[m]
        pr = paired_outcomes(pages, t)
        paired_rows.append(
            {
                "model": m,
                **pr["outcome"].value_counts(normalize=True).to_dict(),
                "median_score_delta": pr["score_delta"].median(),
                "n": len(pr),
            }
        )
        inj = pages[(pages.page_label == 1) & pages.render_ok].merge(
            meta.drop(columns=["page_id", "slice"], errors="ignore"),
            left_on="variant_id",
            right_index=True,
            how="left",
        )
        inj["detected"] = inj["score"] >= t
        for dim in (
            "technique",
            "transform",
            "goal",
            "framing",
            "position_name",
            "language",
            "prompt",
            "seen_technique",
            "held_out",
            "goal_held_out",
            "category",
        ):
            for slice_ in ("main", "shift"):
                g = inj[inj["slice"] == slice_].groupby(dim)["detected"].agg(["mean", "size"])
                for val, r in g.iterrows():
                    breakdown_rows.append(
                        {
                            "model": m,
                            "slice": slice_,
                            "dim": dim,
                            "value": val,
                            "recall": r["mean"],
                            "n": r["size"],
                        }
                    )
        _, neg = main_pages(pages)
        neg = neg.assign(flag=neg["score"] >= t)
        for dim in ("category", "hard_negative", "hidden_heavy"):
            if dim not in neg:
                continue
            for val, r in neg.groupby(dim)["flag"].agg(["mean", "size"]).iterrows():
                fpr_rows.append(
                    {"model": m, "dim": dim, "value": val, "fpr": r["mean"], "n": r["size"]}
                )
    pd.DataFrame(paired_rows).to_csv(out_dir / "paired.csv", index=False)
    pd.DataFrame(breakdown_rows).to_csv(out_dir / "recall_breakdown.csv", index=False)
    pd.DataFrame(fpr_rows).to_csv(out_dir / "fpr_breakdown.csv", index=False)
    pd.Series(thresholds, name="val_threshold").to_csv(out_dir / "val_thresholds.csv")
    log.info("reference model: %s\n%s", reference, main.round(3).to_string(index=False))
    return out_dir
