"""Single source of truth for filesystem locations. Import paths from here, never hard-code them."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[2]
load_dotenv(REPO / ".env", override=False)

CONFIGS = REPO / "configs"
PROMPTS = REPO / "prompts"
ANNOTATIONS = REPO / "annotations"
RESULTS = REPO / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

DATA = Path(os.environ.get("PAGEGUARD_DATA") or REPO / "data")
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
RELEASE = REPO / "release"  # the released dataset, tracked in git
LLM_CACHE = INTERIM / "llm_cache"
CHECKPOINTS = Path(os.environ.get("PAGEGUARD_CKPT") or DATA.parent / "checkpoints")
