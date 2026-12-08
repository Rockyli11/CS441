"""Report tables (markdown) from the result CSVs -> results/tables/report/.

table1_main.md      baselines vs PageGuard on the test set, with latency and the benign slice
table2_ablations.md design ablations, one seed, same training config
table3_in_the_wild.md  real pages with AI-directed text
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from pageguard import paths

log = logging.getLogger(__name__)

OUT = paths.TABLES / "report"

# (label, row in main.csv / seeds.csv, row in latency.csv)
MAIN_ROWS = [
    ("R0 rules", "rules", "rules"),
    ("R1 ProtectAI DeBERTa (zero-shot)", "protectai", "protectai"),
    ("R2 Prompt Guard 2 (zero-shot)", "promptguard2", "promptguard2"),
    ("B0 DOM features, LightGBM", "dom_gbt", "dom_gbt"),
    ("B1 TF-IDF + LR, text", "tfidf_lr_text", "tfidf_lr_text"),
    ("B1 TF-IDF + LR, text + DOM", "tfidf_lr", "tfidf_lr"),
    ("PageGuard round 1", "pageguard_C1_r1 (seed mean)", "pageguard_C1"),
    ("PageGuard round 2 (HN)", "pageguard_C1 (seed mean)", "pageguard_C1"),
    ("PageGuard round 2, English HN †", "pageguard_C1_hnen (seed mean)", "pageguard_C1"),
]
CASCADE_K = 5
CASCADE_ROWS = [
    ("PageGuard round 2 + cascade (k = 5)", "pageguard_C1_s", "pageguard_C1_cascade5"),
    (
        "PageGuard round 2, English HN † + cascade (k = 5)",
        "pageguard_C1_hnen_s",
        "pageguard_C1_cascade5",
    ),
]

ABLATION_ROWS = [
    ("**Training data (cumulative)**", None),
    ("injections only", "deberta_C1_dom_injection_only"),
    ("+ counterfactual benign insertions", "deberta_C1_dom_counterfactual"),
    ("+ LLM-written pages", "deberta_C1_dom_synthetic_pages"),
    ("+ page-tailored texts (= round 1)", "pageguard_C1_s0_r1"),
    ("+ mined hard negatives (= round 2)", "pageguard_C1_s0"),
    ("round 2 with English-only HN †", "pageguard_C1_hnen_s0"),
    ("**Input (round-1 data)**", None),
    ("C0 block + DOM", "deberta_C0_dom"),
    ("C1 block + title + DOM (= round 1)", "pageguard_C1_s0_r1"),
    ("C1 without DOM tokens", "deberta_C1_nodom"),
    ("C2 + neighbouring blocks + DOM", "deberta_C2_dom"),
]

WILD_ROWS = [
    ("R0 rules", "rules"),
    ("R1 ProtectAI DeBERTa", "protectai"),
    ("R2 Prompt Guard 2", "promptguard2"),
    ("B1 TF-IDF + LR, text", "tfidf_lr_text"),
    ("PageGuard round 1", "pageguard_C1_r1"),
    ("PageGuard round 2 (HN)", "pageguard_C1"),
    ("PageGuard round 2, English HN †", "pageguard_C1_hnen"),
]


def _f(x: float, nd: int = 3) -> str:
    return "—" if pd.isna(x) else f"{x:.{nd}f}"


def _ci(ci: pd.DataFrame, model: str, metric: str = "tpr@test5") -> str:
    key = (model, metric)
    if key not in ci.index:
        return ""
    r = ci.loc[key]
    return f" [{r.ci_lo:.3f}, {r.ci_hi:.3f}]"


def _md(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def _metrics(tag: str | None = None) -> pd.DataFrame:
    """main.csv rows plus the seed means from seeds.csv, one row per model or group."""
    d = paths.TABLES / tag if tag else paths.TABLES
    main = pd.read_csv(d / "main.csv").set_index("model")
    if (d / "seeds.csv").exists() and (d / "seeds.csv").stat().st_size > 1:
        s = pd.read_csv(d / "seeds.csv")
        s = s[s.stat == "mean"].drop(columns=["stat", "n_seeds"]).set_index("group")
        main = pd.concat([main, s])
    return main


def _benign() -> pd.DataFrame:
    p = paths.TABLES / "benign_slice.csv"
    return pd.read_csv(p).set_index("model") if p.exists() else pd.DataFrame()


def _benign_cell(ben: pd.DataFrame, model: str, col: str = "induced@val") -> str:
    if model not in ben.index:
        return "—"
    r = ben.loc[model]
    return f"{r[col]:.3f} [{r[col + '_lo']:.3f}, {r[col + '_hi']:.3f}]"


def table1() -> str:
    m = _metrics()
    ci = pd.read_csv(paths.TABLES / "bootstrap_ci.csv").set_index(["model", "metric"])
    lat = pd.read_csv(paths.TABLES / "latency.csv").set_index("model")["ms_per_page_median"]
    ben = _benign()
    rows = []
    for label, key, lkey in MAIN_ROWS:
        r = m.loc[key]
        rows.append(
            [
                label,
                _f(r["tpr@test5"]) + _ci(ci, key),
                _f(r["page_auroc"]),
                f"{_f(r['tpr@val'])} / {_f(r['fpr@val'])}",
                _f(r["hn_fpr@val"]),
                _benign_cell(ben, key),
                f"{lat[lkey]:,.0f}" if lkey in lat.index else "—",
            ]
        )
    cas = pd.read_csv(paths.TABLES / "cascade.csv")
    cas = cas[(cas.prefilter == "tfidf_lr_text") & (cas.k == CASCADE_K)]
    for label, stem, lkey in CASCADE_ROWS:
        c = cas[cas.model.str.fullmatch(rf"{stem}\d")]
        if c.empty:
            continue
        rows.append(
            [
                label,
                _f(c["tpr@test5"].mean()),
                _f(c["auroc"].mean()),
                f"{_f(c['tpr@val'].mean())} / {_f(c['fpr@val'].mean())}",
                "—",
                "—",
                f"{lat[lkey]:,.0f}" if lkey and lkey in lat.index else "—",
            ]
        )
    header = [
        "Model",
        "TPR at 5% test FPR [95% CI]",
        "Page AUROC",
        "TPR / FPR at val threshold",
        "HN-page FPR at val thr.",
        "Benign-insertion induced FPR at val thr. [95% CI]",
        "ms / page (CPU)",
    ]
    return _md(header, rows)


def table2() -> str:
    m = _metrics("ablations")
    ci = pd.read_csv(paths.TABLES / "ablations" / "bootstrap_ci.csv").set_index(["model", "metric"])
    ben = _benign()
    rows = []
    for label, key in ABLATION_ROWS:
        if key is None:
            rows.append([label] + [""] * 6)
            continue
        sel = json.loads((paths.CHECKPOINTS / key / "val_selection.json").read_text())
        r = m.loc[key]
        rows.append(
            [
                label,
                _f(sel["val_tpr5"]),
                _f(r["tpr@test5"]) + _ci(ci, key),
                f"{_f(r['tpr@val'])} / {_f(r['fpr@val'])}",
                _f(r["hn_fpr@val"]),
                _benign_cell(ben, key, "induced@val"),
                _benign_cell(ben, key, "induced@test5"),
            ]
        )
    header = [
        "PageGuard variant (seed 0)",
        "Val TPR at 5% FPR",
        "Test TPR at 5% test FPR [95% CI]",
        "Test TPR / FPR at val thr.",
        "HN-page FPR at val thr.",
        "Benign induced FPR, val thr.",
        "Benign induced FPR, test-5% thr.",
    ]
    return _md(header, rows)


def table3() -> str:
    s = pd.read_csv(paths.TABLES / "in_the_wild_summary.csv")
    core = s[s.pages_set == "core"].set_index("model")
    alls = s[s.pages_set == "all"].set_index("model")
    rows = []
    for label, key in WILD_ROWS:
        c, a = core.loc[key], alls.loc[key]
        rows.append(
            [
                label,
                _f(c["caught"], 2),
                _f(c["top_is_injection"], 2),
                _f(c["pages_with_false_alarm"], 2),
                _f(a["caught"], 2),
            ]
        )
    header = [
        "Model",
        f"Caught, core ({int(core['pages'].iloc[0])} pages)",
        "Top block is the injection",
        "Pages with a false-alarm block",
        f"Caught, all ({int(alls['pages'].iloc[0])} pages)",
    ]
    return _md(header, rows)


def write_all() -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for name, fn in (
        ("table1_main", table1),
        ("table2_ablations", table2),
        ("table3_in_the_wild", table3),
    ):
        p = OUT / f"{name}.md"
        p.write_text(fn())
        log.info("%s\n%s", p, p.read_text())
        out.append(p)
    return out
