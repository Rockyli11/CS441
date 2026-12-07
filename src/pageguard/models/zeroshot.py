"""R1/R2: off-the-shelf prompt-injection classifiers trained on text-only public data.

Scores are log-odds (positive logit minus the log-sum-exp of the others) from fp32 logits:
probabilities from bf16 logits saturate near 1 and tie, which breaks page-level ranking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS = {
    "protectai": ("protectai/deberta-v3-base-prompt-injection-v2", "INJECTION"),
    "promptguard2": ("meta-llama/Llama-Prompt-Guard-2-86M", "LABEL_1"),
}


def log_odds(logits: torch.Tensor, pos: int) -> torch.Tensor:
    others = torch.cat([logits[:, :pos], logits[:, pos + 1 :]], dim=1)
    return logits[:, pos] - torch.logsumexp(others, dim=1)


class ZeroShot:
    def __init__(self, key: str, device: str = "cuda", max_len: int = 512):
        name, self.pos_label = MODELS[key]
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(name, dtype=torch.float32)
            .to(device)
            .eval()
        )
        self.device, self.max_len = device, max_len
        labels = {v: k for k, v in self.model.config.id2label.items()}
        self.pos_index = labels.get(self.pos_label, 1)

    @torch.no_grad()
    def predict(self, df: pd.DataFrame, batch_size: int = 128) -> np.ndarray:
        torch.backends.cuda.matmul.allow_tf32 = True  # fp32 outputs, fast matmuls
        texts = df["text"].tolist()
        order = np.argsort([len(t) for t in texts])
        scores = np.zeros(len(texts), dtype=np.float32)
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            enc = self.tok(
                [texts[j] for j in idx],
                truncation=True,
                max_length=self.max_len,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits.float()
            scores[idx] = log_odds(logits, self.pos_index).cpu().numpy()
        return scores
