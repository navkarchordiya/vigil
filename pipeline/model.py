"""
Phase 4: ML scoring model  +  Phase 5: drift detection & auto-retraining.

THE HEADLINE FEATURE of this project lives here. Production fraud models
decay because fraudsters adapt (concept drift). This module:

1. Scores transactions with a gradient-boosted model (FraudModel).
2. Watches the live feature stream for DISTRIBUTION SHIFT using PSI —
   Population Stability Index, the standard model-monitoring metric in
   banking. PSI compares the histogram of a feature in a reference window
   (what training saw) vs the current window:
       PSI = sum over bins of (cur% - ref%) * ln(cur% / ref%)
   Rules of thumb used in industry: <0.10 stable, 0.10-0.25 moderate
   shift, >0.25 major shift (retraining warranted).
3. On drift, trains a CHALLENGER on recent labeled data and promotes it
   only if it beats the CHAMPION on a fresh holdout — never blind
   promotion (a challenger trained on a bad window could be worse).

WHY PSI AND NOT ACCURACY MONITORING ALONE?
Labels arrive LATE in fraud (chargebacks take days/weeks). PSI needs no
labels — it watches inputs, so it fires days before label-based metrics
even exist. We use PSI as the early-warning trigger, and delayed labels
for the champion/challenger decision. (Econometrics link: PSI on inputs
is a structural-break test on the covariate distribution.)
"""

from __future__ import annotations

import numpy as np
from collections import deque
from dataclasses import dataclass, field
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


# --------------------------------------------------------------------------
# Phase 4: model
# --------------------------------------------------------------------------

class FraudModel:
    """Thin wrapper so the pipeline depends on an interface, not sklearn."""

    def __init__(self, seed: int = 0):
        self.clf = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.1, max_depth=6,
            class_weight="balanced",  # fraud ~ few % of rows
            random_state=seed,
        )
        self.trained = False

    def train(self, X: np.ndarray, y: np.ndarray):
        self.clf.fit(X, y)
        self.trained = True
        return self

    def score(self, x: list[float]) -> float:
        return float(self.clf.predict_proba(np.asarray(x).reshape(1, -1))[0, 1])

    def score_batch(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)[:, 1]

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        p = self.score_batch(X)
        return {
            "auc": roc_auc_score(y, p),
            "avg_precision": average_precision_score(y, p),
        }


# --------------------------------------------------------------------------
# Phase 5: drift monitor
# --------------------------------------------------------------------------

def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two 1-D samples."""
    # Bin edges from the REFERENCE distribution (quantiles -> equal mass).
    qs = np.quantile(reference, np.linspace(0, 1, bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    qs = np.unique(qs)
    if len(qs) < 3:            # near-constant feature: PSI undefined -> 0
        return 0.0
    ref_pct = np.histogram(reference, bins=qs)[0] / len(reference)
    cur_pct = np.histogram(current, bins=qs)[0] / len(current)
    eps = 1e-4
    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


@dataclass
class DriftMonitor:
    feature_names: list[str]
    window: int = 4000            # size of reference/current windows
    threshold: float = 0.25       # industry 'major shift' level
    min_features_drifted: int = 1
    reference: deque = field(init=False)
    current: deque = field(init=False)

    def __post_init__(self):
        self.reference = deque(maxlen=self.window)
        self.current = deque(maxlen=self.window)

    def set_reference(self, X: list[list[float]]):
        self.reference.clear()
        self.reference.extend(X)

    def observe(self, x: list[float]):
        self.current.append(x)

    def check(self) -> dict:
        """Returns per-feature PSI and an overall drift verdict."""
        if len(self.current) < self.window // 2 or not self.reference:
            return {"drifted": False, "psi": {}}
        ref = np.asarray(self.reference)
        cur = np.asarray(self.current)
        scores = {
            name: psi(ref[:, i], cur[:, i])
            for i, name in enumerate(self.feature_names)
        }
        n_drifted = sum(1 for v in scores.values() if v > self.threshold)
        return {"drifted": n_drifted >= self.min_features_drifted,
                "psi": scores}

    def promote_current_to_reference(self):
        self.reference = deque(self.current, maxlen=self.window)
        self.current = deque(maxlen=self.window)


# --------------------------------------------------------------------------
# Phase 5: champion / challenger
# --------------------------------------------------------------------------

def champion_challenger(
    champion: FraudModel,
    X_recent: np.ndarray, y_recent: np.ndarray,
    holdout_frac: float = 0.3,
    seed: int = 1,
) -> tuple[FraudModel, dict]:
    """Train a challenger on recent labeled data; promote only if it beats
    the champion on a time-ordered holdout (never random split — that
    leaks future into past)."""
    n = len(X_recent)
    cut = int(n * (1 - holdout_frac))
    X_tr, y_tr = X_recent[:cut], y_recent[:cut]
    X_ho, y_ho = X_recent[cut:], y_recent[cut:]
    if y_tr.sum() < 5 or y_ho.sum() < 5:
        return champion, {"promoted": False, "reason": "insufficient fraud labels"}

    challenger = FraudModel(seed=seed).train(X_tr, y_tr)
    champ_m = champion.evaluate(X_ho, y_ho)
    chall_m = challenger.evaluate(X_ho, y_ho)
    promoted = chall_m["avg_precision"] > champ_m["avg_precision"]
    report = {
        "promoted": promoted,
        "champion_ap": round(champ_m["avg_precision"], 4),
        "challenger_ap": round(chall_m["avg_precision"], 4),
    }
    return (challenger if promoted else champion), report
