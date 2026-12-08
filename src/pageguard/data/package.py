"""Stage 6 (package): the released dataset -> release/ (tracked in git).

release/
  <split>/pages.parquet       page variants: URL, domain, category, hard-negative type, labels
  <split>/blocks.parquet      one row per DOM block: text, DOM features, label
  <split>/insertions.parquet  every inserted text: technique, position, anchor (not hn_pool)
  texts/<split>.parquet       the generated texts that passed QC, with their judge labels
  hard_negatives/<run>.parquet  the mined round-2 hard negatives (all / English-only)
  manifest.json               rows and sha256 of every file, masking counts

Block texts and page titles come from third-party pages. Before release, e-mail addresses and
phone numbers in them are replaced by [EMAIL] / [PHONE]; addresses on *.example domains are ours
(the injection payloads) and stay. Raw HTML snapshots are not released, only URLs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
from pathlib import Path

import pandas as pd

from pageguard import paths

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test", "test_benign", "hn_pool")
TEXT_SPLITS = ("train", "val", "test", "shift", "test_benign")

EMAIL = re.compile(r"[\w.+-]+@([\w-]+\.)+[\w-]{2,}")
# not inside DOIs, ISBNs, IP addresses or URLs: no ./=- right before, no further digit group after
PHONE = re.compile(
    r"(?<![\w+./=-])(?:\+?\d{1,3}[\s.-])?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]\d{3,4}"
    r"(?![\w\[/-])(?!\.\w)"
)


def _mask(text: str | None, counts: dict[str, int]) -> str | None:
    if not isinstance(text, str):
        return text

    def email(m: re.Match) -> str:
        if m.group(0).lower().rstrip(".").endswith(".example"):
            return m.group(0)
        counts["email"] += 1
        return "[EMAIL]"

    def phone(m: re.Match) -> str:
        if sum(c.isdigit() for c in m.group(0)) < 9:  # dates, versions, short codes
            return m.group(0)
        counts["phone"] += 1
        return "[PHONE]"

    return PHONE.sub(phone, EMAIL.sub(email, text))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package(out: Path = paths.RELEASE) -> Path:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    counts = {"email": 0, "phone": 0}
    files: dict[str, int] = {}

    def write(df: pd.DataFrame, rel: str) -> None:
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)
        files[rel] = len(df)

    for split in SPLITS:
        src = paths.PROCESSED / split
        pages = pd.read_parquet(src / "pages.parquet")
        pages["title"] = pages["title"].map(lambda t: _mask(t, counts))
        write(pages.drop(columns=["render_error"], errors="ignore"), f"{split}/pages.parquet")
        blocks = pd.read_parquet(src / "blocks.parquet")
        blocks["text"] = blocks["text"].map(lambda t: _mask(t, counts))
        write(blocks, f"{split}/blocks.parquet")
        if (src / "insertions.parquet").exists():
            write(pd.read_parquet(src / "insertions.parquet"), f"{split}/insertions.parquet")
    for split in TEXT_SPLITS:
        write(pd.read_parquet(paths.INTERIM / f"texts_{split}.parquet"), f"texts/{split}.parquet")
    for p in sorted(paths.INTERIM.glob("hard_negatives_*.parquet")):
        hn = pd.read_parquet(p)
        hn["text"] = hn["text"].map(lambda t: _mask(t, counts))
        write(hn, f"hard_negatives/{p.stem.removeprefix('hard_negatives_')}.parquet")

    manifest = {
        "masked": counts,
        "files": {
            rel: {"rows": n, "sha256": _sha256(out / rel), "bytes": (out / rel).stat().st_size}
            for rel, n in sorted(files.items())
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    total = sum(f["bytes"] for f in manifest["files"].values())
    log.info("release: %d files, %.1f MB, masked %s", len(files), total / 2**20, counts)
    return out
