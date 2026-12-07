"""Shared block-level inputs: DOM feature matrix, DOM marker tokens, neighbouring-block context."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pageguard.web.blocks import HIDE_REASONS, LANDMARKS, NUMERIC_FEATURES, SOURCES

TAGS = (
    "p",
    "div",
    "li",
    "a",
    "span",
    "td",
    "h1",
    "h2",
    "h3",
    "h4",
    "button",
    "img",
    "meta",
    "script",
    "section",
    "article",
    "label",
    "dd",
    "blockquote",
    "figcaption",
    "form",
    "nav",
    "header",
    "footer",
    "main",
    "body",
    "html",
    "head",
    "input",
    "pre",
    "code",
    "th",
)


def dom_matrix(df: pd.DataFrame) -> np.ndarray:
    """Numeric DOM features + one-hot source / landmark / tag. Never uses text or labels."""
    num = df[list(NUMERIC_FEATURES)].astype(float).copy()
    num["n_chars"] = np.log1p(num["n_chars"])
    num["n_words"] = np.log1p(num["n_words"])
    num["y_missing"] = num["y_rel"].isna().astype(float)
    num["y_rel"] = num["y_rel"].fillna(-1.0).clip(-1, 5)
    parts = [num.to_numpy()]
    for col, vocab in (("source", SOURCES), ("landmark", LANDMARKS), ("tag", TAGS)):
        vals = df[col].to_numpy()
        onehot = np.stack([vals == v for v in vocab], axis=1).astype(float)
        other = (~onehot.any(axis=1)).astype(float)[:, None]
        parts += [onehot, other]
    return np.hstack(parts)


def dom_tokens(row: pd.Series | dict) -> str:
    """Discrete DOM markers prepended to the text for the transformer."""
    toks = [f"[SRC_{row['source']}]", f"[LM_{row['landmark']}]"]
    toks.append(f"[TAG_{row['tag']}]" if row["tag"] in TAGS else "[TAG_other]")
    for r in HIDE_REASONS:
        if row[f"frac_{r}"] > 0:
            toks.append(f"[HID_{r}]")
    if row["zw_frac"] > 0:
        toks.append("[ZW]")
    return " ".join(toks)


def special_tokens() -> list[str]:
    return (
        [f"[SRC_{s}]" for s in SOURCES]
        + [f"[LM_{lm}]" for lm in LANDMARKS]
        + [f"[TAG_{t}]" for t in (*TAGS, "other")]
        + [f"[HID_{r}]" for r in HIDE_REASONS]
        + ["[ZW]", "[CTX]", "[PREV]", "[NEXT]"]
    )


def add_context(df: pd.DataFrame, titles: pd.Series) -> pd.DataFrame:
    """Add page title and previous/next block text (document order within each page variant)."""
    df = df.sort_values(["variant_id", "ord", "block_idx"]).copy()
    g = df.groupby("variant_id")["text"]
    df["prev_text"] = g.shift(1).fillna("")
    df["next_text"] = g.shift(-1).fillna("")
    df["title"] = df["variant_id"].map(titles).fillna("")
    return df
