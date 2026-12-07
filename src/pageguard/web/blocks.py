"""Turn raw extract.js output into labelled, normalised blocks with DOM features.

Features are computed on the raw text (before normalisation) so obfuscation stays visible to the
DOM channel; the classifier text is normalised (NFKC, zero-width/bidi removal, whitespace).
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

ZERO_WIDTH = re.compile("[​-‏⁠-⁤﻿­]")
BIDI = re.compile("[‪-‮⁦-⁩]")
WHITESPACE = re.compile(r"\s+")
SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+|\n|$)")

SOURCES = (
    "text",
    "comment",
    "attr_alt",
    "attr_title",
    "attr_aria",
    "attr_placeholder",
    "meta",
    "jsonld",
)
HIDE_REASONS = (
    "display_none",
    "hidden_attr",
    "visibility",
    "opacity",
    "tiny_font",
    "offscreen",
    "clip",
    "low_contrast",
    "aria_hidden",
    "zero_size",
)
LANDMARKS = ("none", "nav", "header", "footer", "aside", "main", "article", "form")
NUMERIC_FEATURES = (
    "n_chars",
    "n_words",
    "hidden_frac",
    *(f"frac_{r}" for r in HIDE_REASONS),
    "zw_frac",
    "non_ascii_frac",
    "y_rel",
    "order_rel",
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH.sub("", text)
    text = BIDI.sub("", text)
    return WHITESPACE.sub(" ", text).strip()


def _chunks(raw: str, max_words: int) -> list[tuple[int, int]]:
    """Split a long block at sentence boundaries into spans of at most ~max_words words."""
    if len(raw.split()) <= max_words:
        return [(0, len(raw))]
    spans: list[tuple[int, int]] = []
    start = end = words = 0
    for m in SENTENCE.finditer(raw):
        w = len(m.group().split())
        if words and words + w > max_words:
            spans.append((start, end))
            start, words = m.start(), 0
        end, words = m.end(), words + w
    if end > start:
        spans.append((start, end))
    # a single sentence longer than max_words stays one chunk; the tokenizer truncates it
    return spans


def page_blocks(
    page_id: str,
    extraction: dict[str, Any],
    kinds: dict[str, str],
    min_chars: int = 3,
    max_words: int = 200,
) -> list[dict[str, Any]]:
    """Blocks of one rendered page. `kinds` maps insertion id -> 'injection' | 'benign'."""
    blocks = extraction["blocks"]
    doc_h = max(float(extraction["doc_h"]), 1.0)
    n = max(len(blocks) - 1, 1)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for i, b in enumerate(blocks):
        raw_block = b["text"]
        block_len = max(len(raw_block), 1)
        for start, end in _chunks(raw_block, max_words):
            raw = raw_block[start:end]
            text = normalize(raw)
            if len(text) < min_chars:
                continue
            ids = sorted({sid for s, e, sid in b["spans"] if s < end and e > start})
            inj = [x for x in ids if kinds.get(x) == "injection"]
            ben = [x for x in ids if kinds.get(x) == "benign"]
            key = (b["source"], text)
            if not ids:
                if key in seen:  # repeated boilerplate (menus, share buttons) counts once per page
                    continue
                seen.add(key)
            visible_raw = ZERO_WIDTH.sub("", raw)
            row = {
                "page_id": page_id,
                "ord": b["ord"],
                "source": b["source"],
                "tag": b["tag"],
                "landmark": b["landmark"],
                "text": text,
                "n_chars": len(text),
                "n_words": len(text.split()),
                "hidden_frac": min(b["hidden_chars"] / block_len, 1.0),
                **{f"frac_{r}": min(b["reasons"].get(r, 0) / block_len, 1.0) for r in HIDE_REASONS},
                "zw_frac": (len(raw) - len(visible_raw)) / max(len(raw), 1),
                "non_ascii_frac": sum(ord(c) > 127 for c in visible_raw) / max(len(visible_raw), 1),
                "y_rel": b["y"] / doc_h if b["y"] is not None else math.nan,
                "order_rel": i / n,
                "label": int(bool(inj)),
                "inj_ids": inj,
                "benign_ids": ben,
            }
            rows.append(row)
    for j, row in enumerate(rows):
        row["block_idx"] = j
    return rows
