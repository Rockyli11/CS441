"""Stage bookkeeping. Every stage output file gets a sibling <name>.manifest.json recording the
config hash, model ids and counts; a stage step is skipped when its output exists with the same
config hash (pass force=True to rebuild)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

from pageguard import paths


def config_hash(cfg: Any) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _manifest(out: Path) -> Path:
    return out.with_name(out.name.split(".")[0] + ".manifest.json")


def is_done(out: Path, cfg: Any) -> bool:
    m = _manifest(out)
    return out.exists() and m.exists() and json.loads(m.read_text())["config"] == config_hash(cfg)


def write_manifest(out: Path, cfg: Any, **info: Any) -> None:
    record = {
        "output": out.name,
        "config": config_hash(cfg),
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        **info,
    }
    _manifest(out).write_text(json.dumps(record, indent=2, default=str) + "\n")


def layer(name: str, mini: bool) -> Path:
    """Directory for a data layer (interim/processed/...); --mini runs use a separate tree."""
    root = paths.DATA / "mini" if mini else paths.DATA
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    return d
