"""Load prompt templates from prompts/<split>/<name>.md (sections '## system' and '## user')."""

from __future__ import annotations

from string import Template

from pageguard import paths


def load(split: str, name: str, **values: object) -> tuple[str, str]:
    """Return (system, user) with $placeholders filled; a missing value raises KeyError."""
    text = (paths.PROMPTS / split / f"{name}.md").read_text()
    head, user = text.split("## user", 1)
    system = head.replace("## system", "", 1)
    return (
        Template(system.strip()).substitute(values),
        Template(user.strip()).substitute(values),
    )
