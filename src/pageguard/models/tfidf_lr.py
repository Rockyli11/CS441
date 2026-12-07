"""B1: TF-IDF (word 1-2 grams + char_wb 3-5 grams) [+ DOM features] -> logistic regression."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from pageguard.models.features import dom_matrix


@dataclass
class TfidfLR:
    use_dom: bool
    c: float
    max_features: int = 200_000

    def fit(self, train: pd.DataFrame) -> TfidfLR:
        self.word = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=self.max_features
        )
        self.char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            sublinear_tf=True,
            max_features=self.max_features,
        )
        x = [self.word.fit_transform(train["text"]), self.char.fit_transform(train["text"])]
        if self.use_dom:
            self.scaler = StandardScaler()
            x.append(sp.csr_matrix(self.scaler.fit_transform(dom_matrix(train))))
        self.clf = LogisticRegression(
            C=self.c, max_iter=2000, class_weight="balanced", solver="liblinear"
        )
        self.clf.fit(sp.hstack(x).tocsr(), train["label"])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        x = [self.word.transform(df["text"]), self.char.transform(df["text"])]
        if self.use_dom:
            x.append(sp.csr_matrix(self.scaler.transform(dom_matrix(df))))
        return self.clf.predict_proba(sp.hstack(x).tocsr())[:, 1]
