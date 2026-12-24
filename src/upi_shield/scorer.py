"""Real-time scoring: one transaction in, a decision + reasons + alerts out."""
from __future__ import annotations

import math
import time
from datetime import datetime

import joblib
import pandas as pd

from .alerts import build_alert, reason_key
from .features import FEATURES, FeatureState


class FraudShield:
    def __init__(self, model_path: str = "models/fraud_shield.joblib"):
        art = joblib.load(model_path)
        self.model = art["model"]
        self.thresholds = art["thresholds"]
        self.model_name = art.get("model_name", "")
        self.state = FeatureState()
        self.stats = {"scored": 0, "BLOCK": 0, "STEP_UP": 0, "APPROVE": 0}

    def warm_up(self, history: pd.DataFrame) -> int:
        """Load past transactions so the shield knows each customer's normal behaviour."""
        for t in history.sort_values("timestamp").to_dict("records"):
            self.state.update(t)
        return len(history)

    def risk_score(self, p: float) -> int:
        """Map probability to an easy 0-100 score: <40 approve, 40-69 verify, 70+ block."""
        blk, stp = self.thresholds["block"], self.thresholds["step_up"]
        lg = lambda v: math.log10(max(v, 1e-6))
        if p >= blk:
            return int(min(100, 70 + 30 * (lg(p) - lg(blk)) / max(-lg(blk), 1e-6)))
        if p >= stp:
            return int(40 + 29 * (lg(p) - lg(stp)) / max(lg(blk) - lg(stp), 1e-6))
        return int(max(0, 39 * (lg(p) + 6) / max(lg(stp) + 6, 1e-6)))

    def score(self, txn: dict, commit: bool = True) -> dict:
        start = time.perf_counter()
        txn = dict(txn)
        txn.setdefault("timestamp", datetime.now())
        f = self.state.compute(txn)
        x = pd.DataFrame([f])[FEATURES].astype(float)
        p = float(self.model.predict_proba(x)[0])
        decision = "BLOCK" if p >= self.thresholds["block"] else "STEP_UP" if p >= self.thresholds["step_up"] else "APPROVE"

        reasons = []
        if decision != "APPROVE":
            for r in self.model.explain(x, top_k=5):
                key = reason_key(r["group"], f)
                if key and key not in [k["code"] for k in reasons]:
                    reasons.append({"code": key, "impact": r["impact"]})
            if not reasons:  # very obvious fraud: every signal is redundant, list the unusual ones
                for g in ["new_device", "location", "mule_receiver", "pin", "velocity", "txn_type",
                          "receiver_age", "amount", "new_payee"]:
                    key = reason_key(g, f)
                    if key and key not in [k["code"] for k in reasons]:
                        reasons.append({"code": key, "impact": None})
            reasons = reasons[:3]
        alert = build_alert(decision, [r["code"] for r in reasons], f)
        for r, line in zip(reasons, alert["en"].split("\n")[1:]):
            r["text"] = line.lstrip("• ")

        if commit:
            self.state.update(txn)
        self.stats["scored"] += 1
        self.stats[decision] += 1
        return {
            "txn_id": txn.get("txn_id"),
            "decision": decision,
            "risk_score": self.risk_score(p),
            "fraud_probability": round(p, 5),
            "reasons": reasons,
            "alert": alert,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        }
