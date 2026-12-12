"""Heterogeneous treatment effects: segment table + T-learner uplift model.

T-learner: fit one model on control users, one on treatment users, and score
uplift(x) = mu_T(x) - mu_C(x). We fit on a TRAIN split and evaluate the Qini
curve on a held-out TEST split: in-sample Qini curves look great even for
noise (overfitting), which is the classic trap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from .stats import welch

FEATURES = ["is_new", "pre_sessions", "pre_saves", "country", "device"]


def featurise(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df[FEATURES], columns=["country", "device"], dtype=float)


def segment_table(df: pd.DataFrame, metric: str, by: str) -> pd.DataFrame:
    rows = []
    for level, g in df.groupby(by):
        r = welch(g.loc[g.group == 0, metric], g.loc[g.group == 1, metric])
        rows.append(dict(segment=f"{by}={level}", n=len(g), effect=r.effect,
                         rel_effect=r.rel_effect, ci_low=r.ci_low, ci_high=r.ci_high,
                         p_value=r.p_value))
    return pd.DataFrame(rows)


def t_learner(train: pd.DataFrame, test: pd.DataFrame, outcome: str, seed: int = 0):
    """Return predicted uplift for test rows."""
    Xtr, Xte = featurise(train), featurise(test)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0.0)
    kw = dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
              random_state=seed)
    m0 = GradientBoostingRegressor(**kw).fit(Xtr[train.group == 0], train.loc[train.group == 0, outcome])
    m1 = GradientBoostingRegressor(**kw).fit(Xtr[train.group == 1], train.loc[train.group == 1, outcome])
    return m1.predict(Xte) - m0.predict(Xte)


def qini_curve(y: np.ndarray, treat: np.ndarray, score: np.ndarray, n_points: int = 50):
    """Qini curve: target users in descending predicted uplift; at each cutoff,
    Q(k) = sum Y_t(top k) - sum Y_c(top k) * N_t(k)/N_c(k).
    Returns (fraction targeted, Q, random-targeting line)."""
    order = np.argsort(-score)
    y, treat = np.asarray(y, float)[order], np.asarray(treat)[order]
    cy_t = np.cumsum(y * treat)
    cy_c = np.cumsum(y * (1 - treat))
    n_t = np.cumsum(treat)
    n_c = np.cumsum(1 - treat)
    q = cy_t - cy_c * np.divide(n_t, n_c, out=np.zeros_like(cy_t), where=n_c > 0)
    idx = np.linspace(0, len(y) - 1, n_points).astype(int)
    frac = (idx + 1) / len(y)
    return frac, q[idx], frac * q[-1]


def qini_coefficient(frac, q, rand) -> float:
    """Area between the model's Qini curve and random targeting (higher = better)."""
    return float(np.trapezoid(q - rand, frac))
