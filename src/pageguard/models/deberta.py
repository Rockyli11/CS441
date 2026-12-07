"""PageGuard: DeBERTa-v3 block classifier with DOM marker tokens and page context.

Input = segment A: DOM markers + block text; segment B (C1/C2): [CTX] page title, and for C2
[PREV]/[NEXT] neighbouring blocks. Context parts are pre-truncated to fixed token budgets (words
are not tokens: a CJK title or a long URL is one "word"), so truncation only ever cuts the end of
the block text, never the markers or the context.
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
    ctx_tokens: int = 48  # per neighbouring block
    title_tokens: int = 32

    @property
    def name(self) -> str:
        return f"deberta_{self.context}_{'dom' if self.use_dom else 'nodom'}"


def _clip(texts: pd.Series, n_tokens: int, tok) -> list[str]:
    """Cut each text after its first `n_tokens` tokens (on the original characters)."""
    texts = [" ".join(str(t).split()[: 4 * n_tokens]) for t in texts.fillna("")]  # cheap pre-cut
    enc = tok(
        texts,
        add_special_tokens=False,
        truncation=True,
        max_length=n_tokens,
        return_offsets_mapping=True,
    )
    return [
        t[: om[-1][1]] if om else "" for t, om in zip(texts, enc["offset_mapping"], strict=True)
    ]


def segments(df: pd.DataFrame, cfg: DebertaConfig, tok) -> tuple[list[str], list[str] | None]:
    first = [
        (dom_tokens(r) + " " if cfg.use_dom else "") + r["text"] for r in df.to_dict("records")
    ]
    if cfg.context == "C0":
        return first, None
    title = _clip(df["title"], cfg.title_tokens, tok)
    if cfg.context == "C1":
        return first, [f"[CTX] {t}" for t in title]
    prev = _clip(df["prev_text"], cfg.ctx_tokens, tok)
    nxt = _clip(df["next_text"], cfg.ctx_tokens, tok)
    return first, [
        f"[CTX] {t} [PREV] {a} [NEXT] {b}" for t, a, b in zip(title, prev, nxt, strict=True)
    ]


class BlockClassifier:
    def __init__(self, cfg: DebertaConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(cfg.base)
        self.tok.add_special_tokens({"additional_special_tokens": special_tokens()})
        # the classifier head and the embeddings of the added special tokens are random: seed them,
        # or a run's result depends on whatever ran earlier in the same process
        torch.manual_seed(cfg.seed)
        # fp32 master weights: the hub checkpoint is fp16 and transformers keeps that dtype by
        # default, which turns the loss into NaN after the first AdamW step (bf16 autocast only
        # covers the forward pass)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            cfg.base, num_labels=2, dtype=torch.float32
        )
        self.model.resize_token_embeddings(len(self.tok))
        self.model.to(device)

    def encode(self, df: pd.DataFrame) -> list[torch.Tensor]:
        first, second = segments(df, self.cfg, self.tok)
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
                if not torch.isfinite(out.loss):
                    raise FloatingPointError(f"{cfg.name}: non-finite loss at epoch {epoch}")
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
        torch.backends.cuda.matmul.allow_tf32 = True
        for idx, x, mask in self._batches(ids, order, batch_size):
            # fp32 log-odds: bf16 probabilities saturate near 1 and tie across pages
            logits = self.model(input_ids=x, attention_mask=mask).logits.float()
            scores[idx] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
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
        obj.model = AutoModelForSequenceClassification.from_pretrained(
            path, dtype=torch.float32
        ).to(device)
        return obj
