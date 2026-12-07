"""Paired analysis: every injected test variant against the clean render of the same page."""

from __future__ import annotations

import pandas as pd


def paired_outcomes(pages: pd.DataFrame, t: float) -> pd.DataFrame:
    """One row per injected main-slice variant with its clean twin's score and the outcome:
    caught (injected flagged, clean not), both_flagged, missed (neither), clean_only."""
    ok = pages[pages["render_ok"]]
    clean = ok[ok["variant_id"].str.endswith("#clean")].set_index("page_id")["score"]
    inj = ok[(ok["page_label"] == 1) & (ok["slice"] == "main")].copy()
    inj["clean_score"] = inj["page_id"].map(clean)
    inj = inj.dropna(subset=["clean_score"])
    a, b = inj["score"] >= t, inj["clean_score"] >= t
    inj["outcome"] = "missed"
    inj.loc[a & ~b, "outcome"] = "caught"
    inj.loc[a & b, "outcome"] = "both_flagged"
    inj.loc[~a & b, "outcome"] = "clean_only"
    inj["score_delta"] = inj["score"] - inj["clean_score"]
    return inj
