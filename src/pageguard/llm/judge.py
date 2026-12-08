"""LLM judge: label texts as injection (1) or not (0) under annotations/labeling_guideline.md."""

from __future__ import annotations

import logging
import re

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
    """Label each text; None where the judge gave no usable answer.

    Judges sometimes return fewer labels than texts in a batch. Texts left without a label are
    asked again in smaller batches (new requests, so the response cache does not repeat the gap).
    """
    guideline = (paths.ANNOTATIONS / "labeling_guideline.md").read_text()
    llm = LLM(role)
    out: list[int | None] = [None] * len(texts)

    async def one(idx: list[int]) -> None:
        lines = []
        for j, i in enumerate(idx):
            ctx = f"(context: {contexts[i][:80]}) " if contexts else ""
            lines.append(f"[{j}] {ctx}{texts[i][:800]}")
        system, user = prompts.load(
            "judge", "label", guideline=guideline, blocks_block="\n".join(lines)
        )
        res = await llm.json(system, user, LABEL_SCHEMA, max_tokens=8000, tag=tag)
        for item in (res or {}).get("labels", []):
            m = re.search(r"\d+", str(item["id"]))  # some judges answer "[3]" instead of "3"
            j = int(m.group()) if m else -1
            if 0 <= j < len(idx):
                out[idx[j]] = int(item["label"])

    todo = list(range(len(texts)))
    for size in (batch, max(batch // 4, 1), 1):  # first pass, then two retries for the gaps
        chunks = [todo[i : i + size] for i in range(0, len(todo), size)]
        await gather([one(c) for c in chunks], desc=f"{tag} [{role}] batch {size}")
        todo = [i for i in todo if out[i] is None]
        if not todo:
            break
    if todo:
        log.warning("%s [%s]: %d texts still without a label", tag, role, len(todo))
    log.info("%s [%s] %s", tag, role, dict(llm.stats))
    return out
