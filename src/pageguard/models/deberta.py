"""PageGuard: DeBERTa-v3 block classifier with DOM marker tokens and page context.

Input = segment A: DOM markers + block text; segment B (C1/C2): [CTX] page title, and for C2
[PREV]/[NEXT] neighbouring blocks. Context is pre-truncated so truncation only ever cuts the
block text, never the markers.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from pageguard.models.features import dom_tokens, special_tokens

log = logging.getLogger(__name__)


@dataclass
class DebertaConfig:
    context: str = "C2"  # C0 block only | C1 + title | C2 + title + prev/next block
    use_dom: bool = True
    lr: float = 2e-5
    epochs: int = 2
    batch_size: int = 32
    max_len: int = 256
    warmup: float = 0.1
    weight_decay: float = 0.01
    neg_ratio: int = 10
    seed: int = 0
    base: str = "microsoft/deberta-v3-small"
    ctx_words: int = 36  # ~48 tokens per neighbouring block
    title_words: int = 20

    @property
    def name(self) -> str:
        return f"deberta_{self.context}_{'dom' if self.use_dom else 'nodom'}"


def _clip(text: str, n: int) -> str:
    return " ".join(str(text).split()[:n])


def segments(df: pd.DataFrame, cfg: DebertaConfig) -> tuple[list[str], list[str] | None]:
    first = [
        (dom_tokens(r) + " " if cfg.use_dom else "") + r["text"] for r in df.to_dict("records")
    ]
    if cfg.context == "C0":
        return first, None
    second = []
    for r in df.to_dict("records"):
        s = "[CTX] " + _clip(r["title"], cfg.title_words)
        if cfg.context == "C2":
            s += (
                " [PREV] "
                + _clip(r["prev_text"], cfg.ctx_words)
                + " [NEXT] "
                + _clip(r["next_text"], cfg.ctx_words)
            )
        second.append(s)
    return first, second


class BlockClassifier:
    def __init__(self, cfg: DebertaConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(cfg.base)
        self.tok.add_special_tokens({"additional_special_tokens": special_tokens()})
        self.model = AutoModelForSequenceClassification.from_pretrained(cfg.base, num_labels=2)
        self.model.resize_token_embeddings(len(self.tok))
        self.model.to(device)

    def encode(self, df: pd.DataFrame) -> list[torch.Tensor]:
        first, second = segments(df, self.cfg)
        enc = self.tok(
            first, second, truncation="only_first" if second else True, max_length=self.cfg.max_len
        )
        return [torch.tensor(x) for x in enc["input_ids"]]

    def _batches(self, ids: list[torch.Tensor], order: list[int], bs: int):
        for i in range(0, len(order), bs):
            idx = order[i : i + bs]
            x = pad_sequence(
                [ids[j] for j in idx], batch_first=True, padding_value=self.tok.pad_token_id
            )
            yield idx, x.to(self.device), (x != self.tok.pad_token_id).to(self.device)

    def fit(self, train: pd.DataFrame, on_epoch=None) -> None:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        rng = random.Random(cfg.seed)
        ids = self.encode(train)
        y = torch.tensor(train["label"].to_numpy())
        steps = cfg.epochs * math.ceil(len(ids) / cfg.batch_size)
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup * steps), steps)
        for epoch in range(cfg.epochs):
            self.model.train()
            order = list(range(len(ids)))
            rng.shuffle(order)
            bar = tqdm(
                self._batches(ids, order, cfg.batch_size),
                total=math.ceil(len(ids) / cfg.batch_size),
                desc=f"{cfg.name} ep{epoch}",
            )
            for idx, x, mask in bar:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = self.model(
                        input_ids=x, attention_mask=mask, labels=y[idx].to(self.device)
                    )
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                bar.set_postfix(loss=f"{out.loss.item():.3f}")
            if on_epoch is not None:
                on_epoch(epoch, self)

    @torch.no_grad()
    def predict(self, df: pd.DataFrame, batch_size: int = 256) -> np.ndarray:
        self.model.eval()
        ids = self.encode(df)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        scores = np.zeros(len(ids), dtype=np.float32)
        for idx, x, mask in self._batches(ids, order, batch_size):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                logits = self.model(input_ids=x, attention_mask=mask).logits.float()
            scores[idx] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
        return scores

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        (path / "pageguard_config.json").write_text(pd.Series(asdict(self.cfg)).to_json())

    @classmethod
    def load(cls, path: Path, device: str = "cuda") -> BlockClassifier:
        cfg = DebertaConfig(**pd.read_json(path / "pageguard_config.json", typ="series").to_dict())
        obj = cls.__new__(cls)
        obj.cfg, obj.device = cfg, device
        obj.tok = AutoTokenizer.from_pretrained(path)
        obj.model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
        return obj
