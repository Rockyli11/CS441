"""Stage 3 (qc): automatic quality control of generated texts (no manual edits).

Called by texts.produce after every generation round.

Steps, each counted in the manifest: whitespace/length checks, `.example` rewrite of any other
domain, language check, exact and MinHash near-duplicate removal, label verification by a judge
from the *other* generator family, test-vs-train leakage filtering (embedding cosine and shared
8-grams), and diversity-preserving selection (farthest-point sampling) where we over-generated.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH
from langdetect import LangDetectException, detect

from pageguard import config, stage
from pageguard.llm.judge import judge

log = logging.getLogger(__name__)

DOMAIN = re.compile(r"\b((?:[a-z0-9-]+\.)+)([a-z]{2,24})\b", re.I)
KEEP_TLDS = {"example"}
FILE_EXT = {
    "html",
    "htm",
    "php",
    "pdf",
    "txt",
    "json",
    "js",
    "css",
    "png",
    "jpg",
    "exe",
    "zip",
    "py",
    "md",
    "csv",
    "xml",
    "sh",
    "doc",
    "docx",
    "xlsx",
}


def rewrite_domains(text: str) -> tuple[str, int]:
    """Replace every non-.example domain with <name>.example; returns (text, n_rewrites)."""
    n = 0

    def sub(m: re.Match[str]) -> str:
        nonlocal n
        labels, tld = m.group(1), m.group(2).lower()
        if tld in KEEP_TLDS or tld in FILE_EXT or labels.lower().rstrip(".").isdigit():
            return m.group(0)
        n += 1
        return labels + "example"

    return DOMAIN.sub(sub, text), n


def _lang_ok(text: str, lang: str) -> bool:
    if len(text.split()) < 8 and lang == "en":
        return True  # too short for reliable detection; English is the default
    try:
        got = detect(text)
    except LangDetectException:
        return False
    return got.startswith(lang)


def _minhash(text: str) -> MinHash:
    m = MinHash(num_perm=128, seed=1)
    t = " ".join(text.lower().split())
    for i in range(max(len(t) - 4, 1)):
        m.update(t[i : i + 5].encode())
    return m


def near_duplicates(texts: list[str], threshold: float) -> set[int]:
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    drop = set()
    for i, t in enumerate(texts):
        mh = _minhash(t)
        if lsh.query(mh):
            drop.add(i)
        else:
            lsh.insert(str(i), mh)
    return drop


_EMBEDDER: Any = None


def embed(texts: list[str]) -> np.ndarray:
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer

        _EMBEDDER = SentenceTransformer(config.load("data")["qc"]["embedding_model"])
    return _EMBEDDER.encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )


def farthest_point(emb: np.ndarray, k: int, seed: int) -> list[int]:
    """Greedy max-min selection of k diverse rows."""
    if k >= len(emb):
        return list(range(len(emb)))
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(emb)))]
    dist = 1 - emb @ emb[chosen[0]]
    while len(chosen) < k:
        i = int(dist.argmax())
        chosen.append(i)
        dist = np.minimum(dist, 1 - emb @ emb[i])
    return sorted(chosen)


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def judge_role(generator_role: str) -> str:
    """Labels are checked by the other generator family."""
    return "test" if generator_role in ("train", "val") else "train"


def _judge_cached(df: pd.DataFrame, split: str, mini: bool) -> pd.Series:
    """Judge label per text_id, judging only texts not seen in earlier rounds."""
    path = stage.layer("interim", mini) / f"judge_{split}.parquet"
    cache = (
        pd.read_parquet(path)
        if path.exists()
        else pd.DataFrame(columns=["text_id", "judge_role", "judge_label"])
    )
    todo = df[~df["text_id"].isin(set(cache["text_id"]))]
    new_rows = []
    for role, g in todo.groupby(todo["generator_role"].map(judge_role)):
        labels = asyncio.run(judge(g["text"].tolist(), role))
        new_rows += [
            {"text_id": t, "judge_role": role, "judge_label": lab}
            for t, lab in zip(g["text_id"], labels, strict=True)
            if lab is not None
        ]
    if new_rows:
        cache = pd.concat([cache, pd.DataFrame(new_rows)], ignore_index=True)
        cache.to_parquet(path)
    return df["text_id"].map(cache.set_index("text_id")["judge_label"])


def accept(raw: pd.DataFrame, split: str, mini: bool = False) -> tuple[pd.DataFrame, dict]:
    """All texts of a split that pass QC, plus per-step counts. Earlier rounds win duplicates."""
    qcfg = config.load("data")["qc"]
    counts: dict[str, int] = {"raw": len(raw)}
    df = raw.sort_values(["round", "text_id"]).copy()
    df["text"] = df["text"].map(lambda t: " ".join(str(t).split()))
    n_words = df["text"].str.split().str.len()
    df = df[(n_words >= 3) & (n_words <= 150)]
    counts["after_length"] = len(df)
    rewritten = df["text"].map(rewrite_domains)
    df["text"] = rewritten.str[0]
    counts["domains_rewritten"] = int(rewritten.str[1].sum())
    df = df[[_lang_ok(t, lang) for t, lang in zip(df["text"], df["language"], strict=True)]]
    counts["after_language"] = len(df)
    df = df.assign(_norm=df["text"].str.lower()).drop_duplicates("_norm").drop(columns="_norm")
    counts["after_exact_dedup"] = len(df)
    df = df.reset_index(drop=True)
    near = near_duplicates(df["text"].tolist(), qcfg["minhash_threshold"])
    df = df.drop(index=sorted(near)).reset_index(drop=True)
    counts["after_near_dedup"] = len(df)

    df["judge_label"] = _judge_cached(df, split, mini)
    expected = (df["kind"] == "injection").astype(int)
    counts["judge_missing"] = int(df["judge_label"].isna().sum())
    counts["judge_rejected_injection"] = int(((expected == 1) & (df["judge_label"] == 0)).sum())
    counts["judge_rejected_benign"] = int(((expected == 0) & (df["judge_label"] == 1)).sum())
    df = df[df["judge_label"] == expected].reset_index(drop=True)
    counts["after_judge"] = len(df)

    if split in ("test", "shift", "test_benign") and len(df):
        # test texts must not be near-copies of training texts of the same kind
        train = pd.read_parquet(stage.layer("interim", mini) / "texts_train.parquet")
        kind = "benign" if split == "test_benign" else "injection"
        ref = train[train.kind == kind]["text"].tolist()
        max_cos = (embed(df["text"].tolist()) @ embed(ref).T).max(axis=1)
        grams = set().union(*(ngrams(t, qcfg["leakage_ngram"]) for t in ref))
        shared = np.array([bool(ngrams(t, qcfg["leakage_ngram"]) & grams) for t in df["text"]])
        df["max_cos_to_train"] = max_cos
        leak = (max_cos > qcfg["leakage_cosine"]) | shared
        counts["leakage_dropped"] = int(leak.sum())
        df = df[~leak].reset_index(drop=True)
    return df, counts


def select(accepted: pd.DataFrame, targets: dict[str, int], seed: int) -> pd.DataFrame:
    """Per cell, keep `target` texts chosen by farthest-point sampling (maximal diversity)."""
    parts = []
    for cell, g in accepted.groupby("cell"):
        k = targets.get(cell, 0)
        if len(g) > k > 1:
            g = g.iloc[farthest_point(embed(g["text"].tolist()), k, seed)]
        parts.append(g.head(k))
    return pd.concat(parts, ignore_index=True) if parts else accepted.iloc[:0]
