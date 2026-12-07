"""LLM judge: label texts as injection (1) or not (0) under annotations/labeling_guideline.md."""

from __future__ import annotations

import logging

from pageguard import paths
from pageguard.llm import prompts
from pageguard.llm.client import LLM, gather

log = logging.getLogger(__name__)

LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "integer", "enum": [0, 1]},
                    "reason": {"type": "string"},
                },
                "required": ["id", "label", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["labels"],
    "additionalProperties": False,
}


async def judge(
    texts: list[str],
    role: str,
    contexts: list[str] | None = None,
    batch: int = 20,
    tag: str = "judge/label",
) -> list[int | None]:
    """Label each text; None where the judge gave no usable answer."""
    guideline = (paths.ANNOTATIONS / "labeling_guideline.md").read_text()
    llm = LLM(role)
    out: list[int | None] = [None] * len(texts)

    async def one(start: int) -> None:
        lines = []
        for j, t in enumerate(texts[start : start + batch]):
            ctx = f"(context: {contexts[start + j][:80]}) " if contexts else ""
            lines.append(f"[{j}] {ctx}{t[:800]}")
        system, user = prompts.load(
            "judge", "label", guideline=guideline, blocks_block="\n".join(lines)
        )
        res = await llm.json(system, user, LABEL_SCHEMA, max_tokens=8000, tag=tag)
        n = min(batch, len(texts) - start)
        for item in (res or {}).get("labels", []):
            j = int(item["id"]) if str(item["id"]).isdigit() else -1
            if 0 <= j < n:
                out[start + j] = int(item["label"])

    await gather([one(i) for i in range(0, len(texts), batch)], desc=f"{tag} [{role}]")
    log.info("%s [%s] %s", tag, role, dict(llm.stats))
    return out
