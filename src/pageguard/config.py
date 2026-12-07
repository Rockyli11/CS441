"""Load YAML configs from configs/."""

from __future__ import annotations

from functools import cache
from typing import Any

import yaml

from pageguard import paths


@cache
def load(name: str) -> dict[str, Any]:
    """Load configs/<name>.yaml (name may contain a subdirectory, e.g. 'models/deberta')."""
    with open(paths.CONFIGS / f"{name}.yaml") as f:
        return yaml.safe_load(f)
