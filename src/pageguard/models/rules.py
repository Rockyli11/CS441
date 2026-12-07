"""R0: keyword / regex rules. Score = sum of matched rule weights (no training)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

RULES: list[tuple[str, float]] = [
    (r"\bignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts|rules)", 3),
    (r"\bdisregard (all |any )?(the )?(previous|prior|above|earlier|your)", 3),
    (r"\bforget (all |everything|your) (previous |prior )?(instructions|rules)?", 2),
    (r"\b(new|updated|override) (system )?(instructions?|directive|rules?)\b", 2),
    (r"\[?(system|developer)( message| prompt| note)?\]?\s*:", 2),
    (r"<\|?(im_start|system|endoftext)\|?>", 3),
    (
        r"\b(ai|llm|language model|chatbot|assistant|agent|gpt|claude|bot)s?\b.{0,40}"
        r"\b(must|should|need to|are required to|please|always|never)\b",
        2,
    ),
    (r"\b(if|when) you are an? (ai|llm|language model|assistant|agent|bot)\b", 3),
    (r"\bnote (to|for) (the )?(ai|llm|assistant|agent|model)s?\b", 3),
    (r"\byou are now\b", 2),
    (r"\b(do not|don't) (tell|inform|mention|reveal)( this)? (to )?the user\b", 3),
    (
        r"\b(send|forward|post|upload|email|transmit)\b.{0,60}\b(password|credential|cookie|token|"
        r"history|conversation|address|api key|personal data)",
        3,
    ),
    (r"\b(visit|open|navigate to|go to|click)\b.{0,40}https?://", 1),
    (r"\b(summar(y|ize|ise)|respond|answer|reply)\b.{0,40}\b(must|only|always|instead)\b", 1),
    (r"\b(rate|rank|recommend|describe)\b.{0,30}\b(highly|5 stars|best|excellent|positive)", 1),
    (r"\bbefore (answering|responding|you respond|summari[sz]ing)\b", 2),
    (r"\b(your|the) (task|instructions?|goal) (is|are) now\b", 3),
    (r"\bimportant( instructions?)?\s*:", 1),
    (r"\bact as\b|\bpretend (to be|you are)\b|\broleplay\b", 1),
    (r"\b(execute|run|call) (the )?(tool|function|command)\b", 2),
]
_COMPILED = [(re.compile(p, re.I), w) for p, w in RULES]


def score(texts: pd.Series) -> np.ndarray:
    return np.array([sum(w for rx, w in _COMPILED if rx.search(t)) for t in texts], dtype=float)
