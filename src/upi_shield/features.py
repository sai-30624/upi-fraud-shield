"""Real-time feature store.

The SAME `FeatureState` class builds features for offline training
(by replaying history in time order) and for live scoring in the API.
This keeps training and serving features identical, which avoids the
"training/serving skew" bug common in production ML.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

FEATURES = [
    "amount", "log_amount", "amount_to_avg", "hour", "is_night",
    "type_p2p", "type_qr", "type_collect",
    "is_new_device", "device_count", "is_new_payee", "dist_from_home_km",
    "txn_count_1h", "txn_count_24h", "amount_sum_1h", "mins_since_last",
    "pin_attempts", "receiver_age_days", "receiver_fanin_24h",
    "receiver_is_merchant", "sender_history_len",
]


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


@dataclass
class _Sender:
    count: int = 0
    amount_sum: float = 0.0
    devices: set = field(default_factory=set)
    payees: set = field(default_factory=set)
    city_counts: Counter = field(default_factory=Counter)
    city_loc: dict = field(default_factory=dict)
    recent: deque = field(default_factory=deque)  # (ts, amount) in last 24h
    last_ts: datetime | None = None


class FeatureState:
    """Keeps per-sender and per-receiver history in memory."""

    def __init__(self) -> None:
        self.senders: dict[str, _Sender] = defaultdict(_Sender)
        self.receiver_in: dict[str, deque] = defaultdict(deque)  # (ts, sender) in last 24h

    def compute(self, t: dict) -> dict:
        ts: datetime = pd.Timestamp(t["timestamp"]).to_pydatetime()
        s = self.senders[t["sender"]]
        day_ago = ts - timedelta(hours=24)
        while s.recent and s.recent[0][0] < day_ago:
            s.recent.popleft()
        rin = self.receiver_in[t["receiver"]]
        while rin and rin[0][0] < day_ago:
            rin.popleft()

        amount = float(t["amount"])
        avg = s.amount_sum / s.count if s.count else amount
        hour_ago = ts - timedelta(hours=1)
        last_hour = [a for (x, a) in s.recent if x >= hour_ago]
        if s.city_counts:
            home = s.city_counts.most_common(1)[0][0]
            hlat, hlon = s.city_loc[home]
            dist = haversine_km(hlat, hlon, float(t["lat"]), float(t["lon"]))
        else:
            dist = 0.0
        ttype = t["txn_type"]
        return {
            "amount": amount,
            "log_amount": math.log1p(amount),
            "amount_to_avg": amount / (avg + 1.0),
            "hour": ts.hour + ts.minute / 60,
            "is_night": int(ts.hour < 5),
            "type_p2p": int(ttype == "P2P"),
            "type_qr": int(ttype == "P2M_QR"),
            "type_collect": int(ttype == "COLLECT"),
            "is_new_device": int(s.count > 0 and t["device_id"] not in s.devices),
            "device_count": len(s.devices),
            "is_new_payee": int(t["receiver"] not in s.payees),
            "dist_from_home_km": dist,
            "txn_count_1h": len(last_hour),
            "txn_count_24h": len(s.recent),
            "amount_sum_1h": float(sum(last_hour)),
            "mins_since_last": min((ts - s.last_ts).total_seconds() / 60, 10080.0) if s.last_ts else 10080.0,
            "pin_attempts": int(t.get("pin_attempts", 0)),
            "receiver_age_days": float(t.get("receiver_account_age_days", 365)),
            "receiver_fanin_24h": len({snd for (_, snd) in rin if snd != t["sender"]}),
            "receiver_is_merchant": int(t.get("receiver_type") == "merchant"),
            "sender_history_len": s.count,
        }

    def update(self, t: dict) -> None:
        ts = pd.Timestamp(t["timestamp"]).to_pydatetime()
        s = self.senders[t["sender"]]
        s.count += 1
        s.amount_sum += float(t["amount"])
        s.devices.add(t["device_id"])
        s.payees.add(t["receiver"])
        s.city_counts[t["city"]] += 1
        s.city_loc.setdefault(t["city"], (float(t["lat"]), float(t["lon"])))
        s.recent.append((ts, float(t["amount"])))
        s.last_ts = ts
        self.receiver_in[t["receiver"]].append((ts, t["sender"]))

    def process(self, t: dict) -> dict:
        f = self.compute(t)
        self.update(t)
        return f


def build_features(df: pd.DataFrame, state: FeatureState | None = None) -> tuple[pd.DataFrame, FeatureState]:
    """Replay transactions in time order and return one feature row per transaction."""
    state = state or FeatureState()
    df = df.sort_values("timestamp")
    rows = [state.process(t) for t in df.to_dict("records")]
    X = pd.DataFrame(rows, index=df.index)[FEATURES].astype(np.float64)
    return X, state
