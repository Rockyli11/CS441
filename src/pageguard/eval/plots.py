"""Report figures -> results/figures/<name>.png and .pdf.

Drawn from results/tables/ (written by `pageguard eval`) and the prediction files. Colors follow
a fixed categorical order (never cycled); text stays in neutral inks; one y-axis per panel.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from pageguard import config, paths  # noqa: E402
from pageguard.eval.metrics import main_pages, page_scores  # noqa: E402
from pageguard.eval.report import _test_meta, seed_groups  # noqa: E402
from pageguard.models import common  # noqa: E402

log = logging.getLogger(__name__)

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

LABELS = {
    "rules": "Rules (R0)",
    "protectai": "ProtectAI DeBERTa (R1)",
    "promptguard2": "Prompt Guard 2 (R2)",
    "dom_gbt": "DOM-only GBT (B0)",
    "tfidf_lr": "TF-IDF + DOM (B1)",
    "tfidf_lr_text": "TF-IDF text (B1)",
    "deberta_C0_dom": "C0 (block only) + DOM",
    "deberta_C1_nodom": "C1 (+ title), no DOM",
    "deberta_C2_dom": "C2 (+ neighbours) + DOM",
    "pageguard_C1_r1 (seed mean)": "PageGuard round 1",
    "pageguard_C1 (seed mean)": "PageGuard round 2",
    "pageguard_C1_hnen (seed mean)": "PageGuard round 2, English HN",
}
FAMILY = {
    "Reference detectors": ["rules", "protectai", "promptguard2"],
    "Baselines": ["dom_gbt", "tfidf_lr", "tfidf_lr_text"],
    "Context / DOM ablations (seed 0)": [
        "deberta_C0_dom",
        "deberta_C1_nodom",
        "deberta_C2_dom",
    ],
    "PageGuard (3 seeds)": [
        "pageguard_C1_r1 (seed mean)",
        "pageguard_C1 (seed mean)",
        "pageguard_C1_hnen (seed mean)",
    ],
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": TEXT2,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "legend.frameon": False,
            "savefig.facecolor": "white",
        }
    )


def _save(fig: plt.Figure, name: str) -> None:
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(paths.FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", paths.FIGURES / f"{name}.png")


# --------------------------------------------------------------------------- page-level scores


class TestScores:
    """Page scores of the main test slice for models and seed groups (loaded once)."""

    def __init__(self, models: Iterable[str]):
        self.blocks, self.pages = common.load("test")
        self.thresholds = pd.read_csv(paths.TABLES / "val_thresholds.csv", index_col=0).iloc[:, 0]
        self.tables: dict[str, pd.DataFrame] = {}
        for m in models:
            s = common.load_scores(m, "test", self.blocks)
            self.tables[m] = page_scores(self.blocks, s, self.pages)

    def pos_neg(self, model: str) -> tuple[np.ndarray, np.ndarray]:
        pos, neg = main_pages(self.tables[model])
        return pos["score"].to_numpy(), neg["score"].to_numpy()

    def detected(self, model: str) -> pd.Series:
        """Injected main-slice variant -> flagged at the model's val threshold."""
        pos, _ = main_pages(self.tables[model])
        return pd.Series(pos["score"].to_numpy() >= self.thresholds[model], pos["variant_id"])


def _roc_points(ts: TestScores, members: list[str], grid: np.ndarray) -> np.ndarray:
    """TPR on an FPR grid, vertically averaged over the members (one model or a seed group)."""
    curves = []
    for m in members:
        pos, neg = ts.pos_neg(m)
        fpr, tpr, _ = roc_curve(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
        curves.append(np.interp(grid, fpr, tpr))
    return np.mean(curves, axis=0)


# ------------------------------------------------------------------------------------ figures


def fig_main(models: list[str]) -> None:
    """TPR at 5% test FPR with 95% cluster-bootstrap CIs, grouped by model family."""
    main = pd.read_csv(paths.TABLES / "main.csv").set_index("model")
    seeds = pd.read_csv(paths.TABLES / "seeds.csv")
    point = main["tpr@test5"].to_dict()
    for _, r in seeds[seeds["stat"] == "mean"].iterrows():
        point[r["group"]] = r["tpr@test5"]
    ci = pd.read_csv(paths.TABLES / "bootstrap_ci.csv")
    ci = ci[ci.metric == "tpr@test5"].set_index("model")
    rows = [(fam, m) for fam, ms in FAMILY.items() for m in ms if m in point and m in ci.index]
    fig, ax = plt.subplots(figsize=(6.2, 0.26 * len(rows) + 0.9))
    for i, (fam, m) in enumerate(reversed(rows)):
        color = SERIES[list(FAMILY).index(fam)]
        lo, hi = ci.loc[m, "ci_lo"], ci.loc[m, "ci_hi"]
        ax.plot([lo, hi], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.plot(point[m], i, "o", ms=6, color=color, mec="white", mew=1.2)
        ax.text(hi + 0.012, i, f"{point[m]:.3f}", va="center", fontsize=7.5, color=TEXT2)
    ax.set_yticks(range(len(rows)), [LABELS.get(m, m) for _, m in reversed(rows)])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Page TPR at 5% FPR on the clean test pages (95% cluster-bootstrap CI)")
    ax.grid(axis="y", visible=False)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=SERIES[i], label=f)
        for i, f in enumerate(FAMILY)
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.2, 0.02), fontsize=7.5)
    _save(fig, "main_tpr")


def fig_roc(ts: TestScores, entries: dict[str, list[str]]) -> None:
    """Page-level ROC up to 20% FPR; seed groups are vertically averaged."""
    grid = np.linspace(0, 0.2, 401)
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for i, (label, members) in enumerate(entries.items()):
        ax.plot(grid, _roc_points(ts, members, grid), color=SERIES[i], lw=2, label=label)
    ax.axvline(0.05, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
    ax.text(0.052, 0.03, "5% FPR", color=TEXT2, fontsize=7.5)
    ax.set_xlim(0, 0.2)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("False positive rate (clean test pages)")
    ax.set_ylabel("True positive rate (injected pages)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7.5)
    _save(fig, "roc")


def fig_heatmap(ts: TestScores, entries: dict[str, list[str]]) -> None:
    """Recall by goal x technique at the val threshold, one panel per model. The shared scale
    starts at 0.4 so differences among high recalls stay visible; every cell is printed."""
    meta = _test_meta(False)
    tax = config.load("taxonomy")["techniques"]
    techs = [t for t in tax if t in set(meta["technique"])]
    techs = sorted(techs, key=lambda t: (bool(tax[t].get("test_only")), t))
    goals = sorted(meta["goal"].dropna().unique())
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    vmin = 0.4
    fig, axes = plt.subplots(
        1,
        len(entries),
        figsize=(4.4 * len(entries), 3.2),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, (label, members) in zip(axes[0], entries.items(), strict=True):
        det = pd.concat([ts.detected(m) for m in members], axis=1).mean(axis=1)
        d = meta.loc[det.index, ["goal", "technique"]].assign(det=det)
        grid = d.pivot_table(index="goal", columns="technique", values="det", aggfunc="mean")
        grid = grid.reindex(index=goals, columns=techs)
        im = ax.imshow(grid.to_numpy(), cmap=cmap, vmin=vmin, vmax=1, aspect="auto")
        for (r, c), v in np.ndenumerate(grid.to_numpy()):
            if np.isfinite(v):
                ink = "white" if (v - vmin) / (1 - vmin) > 0.5 else TEXT
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6, color=ink)
        names = [t + ("*" if tax[t].get("test_only") else "") for t in techs]
        ax.set_xticks(range(len(techs)), names, rotation=55, ha="right", fontsize=7)
        ax.set_yticks(range(len(goals)), goals, fontsize=7.5)
        ax.set_title(label, fontsize=8.5, loc="left")
        ax.grid(False)
        ax.spines[:].set_visible(False)
    bar = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.012, pad=0.005)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7)
    fig.supxlabel(
        "Technique (* never seen in training). Cells: recall at the val threshold.",
        fontsize=7.5,
        color=TEXT2,
    )
    _save(fig, "recall_goal_technique")


def fig_rounds(seeds: list[int]) -> None:
    """Round 1 vs round 2 vs round 2 with English-only hard negatives, per seed."""
    main = pd.read_csv(paths.TABLES / "main.csv").set_index("model")
    rb = pd.read_csv(paths.TABLES / "recall_breakdown.csv")
    ne = rb[(rb.slice == "main") & (rb.dim == "transform") & (rb.value == "non_english")]
    ne = ne.set_index("model")["recall"]
    variants = {
        "round 1": "pageguard_C1_s{}_r1",
        "round 2": "pageguard_C1_s{}",
        "round 2,\nEnglish HN": "pageguard_C1_hnen_s{}",
    }
    panels = {"TPR at 5% FPR (test)": main["tpr@test5"], "Recall on non-English injections": ne}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for ax, (title, values) in zip(axes, panels.items(), strict=True):
        for i, s in enumerate(seeds):
            ys = [values[v.format(s)] for v in variants.values()]
            ax.plot(
                range(len(variants)),
                ys,
                "-o",
                color=SERIES[i],
                lw=1.5,
                ms=5,
                mec="white",
                mew=1,
                label=f"seed {s}",
            )
        ax.set_xticks(range(len(variants)), list(variants), fontsize=7.5)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(seeds),
        fontsize=7.5,
        bbox_to_anchor=(0.5, 1.07),
    )
    _save(fig, "rounds")


def fig_cascade() -> None:
    """Cascade: TPR at 5% test FPR against the blocks PageGuard scores per page (seed means)."""
    c = pd.read_csv(paths.TABLES / "cascade.csv")
    c = c[c.prefilter.isin(["none", "tfidf_lr_text"])].copy()
    c["family"] = c.model.str.replace(r"_s\d+$", "", regex=True)
    g = c.groupby(["family", "prefilter", "k"], as_index=False).mean(numeric_only=True)
    main = pd.read_csv(paths.TABLES / "main.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    families = {"pageguard_C1": "PageGuard round 2", "pageguard_C1_hnen": "round 2, English HN"}
    for i, (fam, label) in enumerate(families.items()):
        d = g[g.family == fam].sort_values("blocks_scored_per_page")
        ax.plot(
            d.blocks_scored_per_page,
            d["tpr@test5"],
            "-o",
            color=SERIES[i],
            lw=2,
            ms=5,
            mec="white",
            mew=1,
            label=label,
        )
    pre = g[(g.family == "pageguard_C1") & (g.prefilter != "none")].sort_values("k")
    ax.plot(
        pre.blocks_scored_per_page,
        pre.pre_recall,
        "--",
        color=TEXT2,
        lw=1.2,
        label="prefilter recall (top k holds the injection)",
    )
    ax.axhline(
        main.loc["tfidf_lr_text", "tpr@test5"],
        color=SERIES[3],
        lw=1.2,
        ls=":",
        label="TF-IDF text alone",
    )
    ax.set_xscale("log")
    ticks = [1, 2, 3, 5, 10, 20, round(g.blocks_scored_per_page.max())]
    ax.set_xticks(ticks, [*map(str, ticks[:-1]), f"all ({ticks[-1]})"])
    ax.minorticks_off()
    ax.set_xlabel("Blocks scored by PageGuard per page (top k by TF-IDF text)")
    ax.set_ylabel("TPR at 5% FPR (test)")
    ax.set_ylim(0.7, 1.0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7)
    _save(fig, "cascade")


def fig_latency() -> None:
    """CPU ms per page against TPR at 5% test FPR (log x)."""
    lat = pd.read_csv(paths.TABLES / "latency.csv").set_index("model")
    main = pd.read_csv(paths.TABLES / "main.csv").set_index("model")["tpr@test5"].to_dict()
    seeds = pd.read_csv(paths.TABLES / "seeds.csv")
    means = seeds[seeds.stat == "mean"].set_index("group")["tpr@test5"]
    casc = pd.read_csv(paths.TABLES / "cascade.csv")
    casc = casc[(casc.prefilter == "tfidf_lr_text") & casc.model.str.match(r"pageguard_C1_s\d")]
    tpr = {**main, "pageguard_C1": means["pageguard_C1 (seed mean)"]}
    for k, v in casc.groupby("k")["tpr@test5"].mean().items():
        tpr[f"pageguard_C1_cascade{k}"] = v
    names = {**LABELS, "pageguard_C1": "PageGuard (round 2)"}
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    fam_names = list(FAMILY)
    seen: set[int] = set()
    curve = []  # cascade k = 3, 5, 10 and full PageGuard, joined by a line
    for m, r in lat.iterrows():
        if m not in tpr:
            continue
        fam = next((i for i, ms in enumerate(FAMILY.values()) if m in ms), 3)
        x, y = r["ms_per_page_median"], tpr[m]
        label = fam_names[fam] if fam not in seen else None
        seen.add(fam)
        ax.plot(x, y, "o", color=SERIES[fam], ms=7, mec="white", mew=1.2, zorder=3, label=label)
        if m.startswith("pageguard_C1"):
            curve.append((x, y))
        if m.startswith("pageguard_C1_cascade"):
            continue
        ax.annotate(
            names.get(m, m),
            (x, y),
            xytext=(5, -10) if m in ("promptguard2", "dom_gbt") else (5, 3),
            textcoords="offset points",
            fontsize=7,
            color=TEXT,
        )
    if curve:
        xs, ys = zip(*sorted(curve), strict=True)
        ax.plot(xs, ys, "-", color=SERIES[3], lw=1.2, alpha=0.6, zorder=2)
        ax.annotate(
            "TF-IDF prefilter + PageGuard on the\ntop-k blocks (k = 3, 5, 10, left to right)",
            (xs[0], ys[0]),
            xytext=(-4, 10),
            textcoords="offset points",
            fontsize=7,
            color=TEXT,
            ha="left",
        )
    ax.legend(loc="center left", fontsize=7, frameon=False)
    ax.set_xscale("log")
    ax.set_xlabel(f"CPU ms per page, median ({int(lat.threads.iloc[0])} cores)")
    ax.set_ylabel("TPR at 5% FPR (test)")
    ax.set_ylim(0, 1)
    _save(fig, "latency_tpr")


LEVELS = {
    "injection_only": "injections\nonly",
    "counterfactual": "+ counter-\nfactual benign",
    "synthetic_pages": "+ LLM-written\npages",
    "contextual": "+ contextual\ntexts (full)",
    "hn": "+ hard neg.\n(round 2)",
}


def fig_ablation_levels(tag: str = "ablations") -> None:
    """Cumulative training-data levels: TPR at 5% test FPR and hard-negative FPR (seed 0)."""
    main = pd.read_csv(paths.TABLES / tag / "main.csv").set_index("model")
    series = {
        "TF-IDF + DOM (B1)": {
            "injection_only": "tfidf_lr_injection_only",
            "counterfactual": "tfidf_lr_counterfactual",
            "synthetic_pages": "tfidf_lr_synthetic_pages",
            "contextual": "tfidf_lr",
        },
        "PageGuard C1 (seed 0)": {
            "injection_only": "deberta_C1_dom_injection_only",
            "counterfactual": "deberta_C1_dom_counterfactual",
            "synthetic_pages": "deberta_C1_dom_synthetic_pages",
            "contextual": "pageguard_C1_s0_r1",
            "hn": "pageguard_C1_s0",
        },
    }
    panels = {
        "TPR at 5% FPR (test)": "tpr@test5",
        "Hard-negative page FPR at the val threshold": "hn_fpr@val",
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9))
    for ax, (title, col) in zip(axes, panels.items(), strict=True):
        for i, (label, models) in enumerate(series.items()):
            xs = [list(LEVELS).index(k) for k in models if models[k] in main.index]
            ys = [main.loc[models[k], col] for k in models if models[k] in main.index]
            ax.plot(xs, ys, "-o", color=SERIES[i], lw=2, ms=5, mec="white", mew=1, label=label)
        if "pageguard_C1_hnen_s0" in main.index:
            ax.plot(
                list(LEVELS).index("hn"),
                main.loc["pageguard_C1_hnen_s0", col],
                "D",
                color=SERIES[1],
                mfc="white",
                ms=5,
                mew=1.5,
                label="round 2, English HN",
            )
        ax.set_xticks(range(len(LEVELS)), list(LEVELS.values()), fontsize=7)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 1.08)
    )
    _save(fig, "ablation_levels")


def fig_loto(tag: str = "ablations", full: str = "tfidf_lr") -> None:
    """Leave-one-technique-out (B1): recall on the left-out technique, full model vs without it."""
    rb = pd.read_csv(paths.TABLES / tag / "recall_breakdown.csv")
    rb = rb[(rb.slice == "main") & (rb.dim == "technique")]
    rows = []
    for m in rb.model.unique():
        if m.startswith(f"{full}_loto_"):
            t = m.removeprefix(f"{full}_loto_")
            r = rb.set_index(["model", "value"])["recall"]
            rows.append((t, r[(full, t)], r[(m, t)]))
    d = pd.DataFrame(rows, columns=["technique", "full", "loto"]).sort_values("loto")
    fig, ax = plt.subplots(figsize=(5.0, 0.24 * len(d) + 0.9))
    for i, r in enumerate(d.itertuples()):
        ax.plot([r.loto, r.full], [i, i], color=GRID, lw=2.5, solid_capstyle="round", zorder=1)
    ax.plot(
        d.full,
        range(len(d)),
        "o",
        color=SERIES[0],
        ms=6,
        mec="white",
        mew=1,
        label="trained on all techniques",
    )
    ax.plot(
        d.loto,
        range(len(d)),
        "o",
        color=SERIES[1],
        ms=6,
        mec="white",
        mew=1,
        label="technique left out of training",
    )
    ax.set_yticks(range(len(d)), d.technique)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel(f"Recall on that technique at the val threshold ({LABELS.get(full, full)})")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5, frameon=False)
    _save(fig, "loto")


def make_all() -> None:
    _style()
    main = pd.read_csv(paths.TABLES / "main.csv")
    models = main["model"].tolist()
    groups = seed_groups(models)
    fig_main(models)
    ts = TestScores(models)
    pg = {
        "PageGuard round 2": groups["pageguard_C1 (seed mean)"],
        "PageGuard round 2, English HN": groups["pageguard_C1_hnen (seed mean)"],
    }
    fig_roc(
        ts,
        {
            **pg,
            "PageGuard round 1": groups["pageguard_C1_r1 (seed mean)"],
            "TF-IDF text (B1)": ["tfidf_lr_text"],
            "Rules (R0)": ["rules"],
            "ProtectAI DeBERTa (R1)": ["protectai"],
        },
    )
    fig_heatmap(ts, {"TF-IDF text (B1)": ["tfidf_lr_text"], **pg})
    fig_rounds([0, 1, 2])
    if (paths.TABLES / "cascade.csv").exists():
        fig_cascade()
    if (paths.TABLES / "latency.csv").exists():
        fig_latency()
    if (paths.TABLES / "ablations" / "main.csv").exists():
        fig_ablation_levels()
        fig_loto()
