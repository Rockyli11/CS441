"""B0: LightGBM on DOM features only (no text). Measures how far hiding cues alone go."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from pageguard.models.features import dom_matrix


def fit(train: pd.DataFrame, val: pd.DataFrame, seed: int) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
    )
    model.fit(
        dom_matrix(train),
        train["label"],
        eval_X=dom_matrix(val),
        eval_y=val["label"],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model


def predict(model: lgb.LGBMClassifier, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(dom_matrix(df))[:, 1]
