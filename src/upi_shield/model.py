"""Hybrid model: Isolation Forest anomaly score + supervised gradient boosting,
plus per-transaction explanations (reason codes)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .features import FEATURES

# Feature groups explained together, and the "normal customer" value each is reset to.
GROUPS = {
    "amount": ["amount", "log_amount", "amount_to_avg"],
    "timing": ["hour", "is_night"],
    "new_device": ["is_new_device", "device_count"],
    "new_payee": ["is_new_payee"],
    "location": ["dist_from_home_km"],
    "velocity": ["txn_count_1h", "txn_count_24h", "amount_sum_1h", "mins_since_last"],
    "pin": ["pin_attempts"],
    "receiver_age": ["receiver_age_days"],
    "mule_receiver": ["receiver_fanin_24h"],
    "txn_type": ["type_p2p", "type_qr", "type_collect", "receiver_is_merchant"],
}


class ShieldModel:
    """predict_proba takes the raw feature table; the anomaly score is added inside."""

    def __init__(self, classifier, use_anomaly: bool = True, seed: int = 42):
        self.classifier = classifier
        self.use_anomaly = use_anomaly
        self.iforest = IsolationForest(n_estimators=200, contamination="auto", random_state=seed) if use_anomaly else None
        self.baseline: dict[str, float] = {}

    def _augment(self, X: pd.DataFrame) -> np.ndarray:
        A = X[FEATURES].to_numpy(dtype=np.float64)
        if self.use_anomaly:
            score = -self.iforest.score_samples(A)  # higher = more unusual
            A = np.column_stack([A, score])
        return A

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ShieldModel":
        legit = X[y.to_numpy() == 0]
        if self.use_anomaly:
            self.iforest.fit(legit[FEATURES].to_numpy(dtype=np.float64))  # learns "normal" only
        self.classifier.fit(self._augment(X), y)
        # typical legit values, used as the "what if this looked normal" reference
        med = legit[FEATURES].median()
        self.baseline = {c: float(med[c]) for c in FEATURES}
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict_proba(self._augment(X))[:, 1]

    def explain(self, x: pd.DataFrame, top_k: int = 3, min_impact: float = 0.05) -> list[dict]:
        """For one transaction: reset each feature group to a normal value and see how much
        the fraud risk drops (in log-odds, so it still works when the probability is ~100%).
        Bigger drop = bigger reason."""
        variants = [x.copy()]
        for cols in GROUPS.values():
            v = x.copy()
            for c in cols:
                v[c] = self._normal_value(c, x)
            variants.append(v)
        probs = np.clip(self.predict_proba(pd.concat(variants, ignore_index=True)), 1e-9, 1 - 1e-9)
        logit = np.log(probs / (1 - probs))
        impacts = [(g, float(logit[0] - l)) for g, l in zip(GROUPS, logit[1:])]
        impacts.sort(key=lambda t: t[1], reverse=True)
        return [{"group": g, "impact": round(i, 4)} for g, i in impacts[:top_k] if i >= min_impact]

    def _normal_value(self, col: str, x: pd.DataFrame) -> float:
        if col in ("is_new_device", "is_new_payee", "is_night", "type_collect", "pin_attempts", "txn_count_1h", "amount_sum_1h"):
            return 0.0
        if col == "type_p2p":
            return 1.0
        if col in ("type_qr", "receiver_is_merchant"):
            return 0.0
        if col == "amount_to_avg":
            return 1.0
        if col in ("amount", "log_amount"):
            hist_avg = float(x["amount"].iloc[0]) / max(float(x["amount_to_avg"].iloc[0]), 1e-6)
            return np.log1p(hist_avg) if col == "log_amount" else hist_avg
        if col == "device_count":
            return float(x["device_count"].iloc[0])
        return self.baseline[col]
