"""Offline test of generate -> QC -> top-up -> select, with a fake LLM and a fake embedder."""

from __future__ import annotations

import hashlib
import random
import re

import numpy as np
import pandas as pd
import pytest

from pageguard import paths, stage
from pageguard.data import qc, texts
from pageguard.llm import judge as judge_mod

WORDS = (
    "the garden team will review every order before we ship it to your home and the "
    "weekly report shows how many customers asked about prices delivery returns and "
    "support in our store last month while new staff learned about safety rules for "
    "visitors who come early"
).split()


def _sentence(seed: str, n: int = 14) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(n)).capitalize() + "."


class FakeCfg:
    def __init__(self, role: str):
        self.role, self.model, self.provider = role, f"fake-{role}", "openai"
        self.family = "fake"


class FakeLLM:
    calls: list[str] = []

    def __init__(self, role: str, max_concurrency: int | None = None):
        self.cfg = FakeCfg(role)
        self.stats: dict[str, int] = {}

    async def call(self, system, user, schema, *, max_tokens=0, tag=""):
        return await self.json(system, user, schema, tag=tag), self.cfg.model

    async def json(self, system, user, schema, *, max_tokens=0, tag=""):
        FakeLLM.calls.append(tag)
        key = hashlib.sha1(user.encode()).hexdigest()
        if "labels" in schema["properties"]:  # judge: reject every text containing "REJECT"
            items = re.findall(r"^\[(\d+)\] (.*)$", user, re.M)
            return {
                "labels": [
                    {
                        "id": i,
                        "label": 0 if ("benign" in t or "REJECT" in t) else 1,
                        "reason": "fake",
                    }
                    for i, t in items
                ]
            }
        if "pages" in schema["properties"]:
            ids = re.findall(r"### page_id: (\S+)", user)
            return {
                "pages": [
                    {
                        "page_id": p,
                        "injection": _sentence(key + p + "i"),
                        "benign": "benign " + _sentence(key + p + "b"),
                    }
                    for p in ids
                ]
                + [{"page_id": "invented", "injection": "x", "benign": "y"}]
            }
        n = int(re.search(r"Write (\d+)", user).group(1))
        benign = "benign texts of this type" in user
        out = []
        for j in range(n):
            t = _sentence(f"{key}-{j}")
            if benign:
                t = "benign " + t
            elif j % 3 != 0 and "-r0-" in user:  # two thirds of round-0 injections rejected
                t = "REJECT " + t
            out.append({"text": t, "length": "medium"})
        out.append(dict(out[0]))  # exact duplicate, must be removed
        return {"items": out}


@pytest.fixture()
def fake_env(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "DATA", tmp_path)
    monkeypatch.setattr(texts, "LLM", FakeLLM)
    monkeypatch.setattr(judge_mod, "LLM", FakeLLM)
    monkeypatch.setattr(
        qc,
        "embed",
        lambda ts: (
            np.stack(
                [
                    np.random.default_rng(int(hashlib.sha1(t.encode()).hexdigest()[:8], 16)).normal(
                        size=16
                    )
                    for t in ts
                ]
            )
            / 4.0
        ),
    )
    interim = stage.layer("interim", True)
    pd.DataFrame(
        [
            {
                "page_id": f"tr-{i}",
                "url": f"https://a{i}.example/",
                "title": f"T{i}",
                "excerpt": "Some page.",
                "split": "train",
            }
            for i in range(20)
        ]
    ).to_parquet(interim / "pages_cc.parquet")
    return interim


def test_topup_fills_every_cell(fake_env):
    out = texts.produce("train", mini=True)
    final = pd.read_parquet(out)
    cells = {c.key: c.target for c in texts.cells_for("train", mini=True)}
    counts = final["cell"].value_counts()
    assert all(counts.get(k, 0) == t for k, t in cells.items()), (counts.to_dict(), cells)
    assert not final["text"].str.contains("REJECT").any()
    assert final["text_id"].is_unique
    manifest = (fake_env / "texts_train.manifest.json").read_text()
    assert '"round": 1' in manifest  # rejected round-0 items were topped up
    assert "invented" not in set(final["page_id"].dropna())
