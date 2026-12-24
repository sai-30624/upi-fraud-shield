import os
import sys
from datetime import datetime, timedelta

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from upi_shield.alerts import build_alert  # noqa: E402
from upi_shield.features import FEATURES, FeatureState, build_features, haversine_km  # noqa: E402
from upi_shield.simulate import simulate  # noqa: E402

T0 = datetime(2026, 9, 1, 12)


def txn(**kw):
    base = dict(timestamp=T0, sender="a@okaxis", receiver="b@ybl", receiver_type="person", amount=500.0,
                txn_type="P2P", device_id="d1", city="Guntur", lat=16.307, lon=80.436,
                pin_attempts=0, receiver_account_age_days=500)
    base.update(kw)
    return base


def test_haversine_guntur_hyderabad():
    assert 230 < haversine_km(16.307, 80.436, 17.385, 78.487) < 250


def test_new_device_and_payee_flags():
    s = FeatureState()
    s.process(txn())
    f = s.compute(txn(timestamp=T0 + timedelta(minutes=10), device_id="d2", receiver="c@ybl"))
    assert f["is_new_device"] == 1 and f["is_new_payee"] == 1
    f2 = s.compute(txn(timestamp=T0 + timedelta(minutes=10)))
    assert f2["is_new_device"] == 0 and f2["is_new_payee"] == 0


def test_velocity_window_and_amount_ratio():
    s = FeatureState()
    for m in range(3):
        s.process(txn(timestamp=T0 + timedelta(minutes=m)))
    f = s.compute(txn(timestamp=T0 + timedelta(minutes=30), amount=5000))
    assert f["txn_count_1h"] == 3
    assert f["amount_to_avg"] == pytest.approx(5000 / 501)
    later = s.compute(txn(timestamp=T0 + timedelta(hours=30)))
    assert later["txn_count_24h"] == 0  # old payments drop out of the 24 h window


def test_mule_fanin_counts_unique_other_senders():
    s = FeatureState()
    for i in range(5):
        s.process(txn(sender=f"v{i}@ybl", receiver="mule@ybl", timestamp=T0 + timedelta(minutes=i)))
    f = s.compute(txn(receiver="mule@ybl", timestamp=T0 + timedelta(minutes=9)))
    assert f["receiver_fanin_24h"] == 5


def test_simulator_and_features_shape():
    df = simulate(n_users=200, n_days=10, seed=1)
    assert df.is_fraud.sum() > 0 and df.timestamp.is_monotonic_increasing
    X, _ = build_features(df)
    assert list(X.columns) == FEATURES and len(X) == len(df) and not X.isna().any().any()


def test_alert_has_three_languages():
    f = {k: 0 for k in FEATURES} | {"amount": 9999, "amount_to_avg": 12.0, "hour": 14.5, "type_collect": 1}
    a = build_alert("BLOCK", ["collect", "amount"], f)
    assert set(a) == {"en", "hi", "te"}
    assert "₹9,999" in a["en"] and "కలెక్ట్" in a["te"] and "कलेक्ट" in a["hi"]


MODEL = os.path.join(os.path.dirname(__file__), "..", "models", "fraud_shield.joblib")
DATA = os.path.join(os.path.dirname(__file__), "..", "data", "transactions.csv")


@pytest.mark.skipif(not (os.path.exists(MODEL) and os.path.exists(DATA)), reason="train the model first")
def test_end_to_end_demo_cases():
    from upi_shield.demo import make_cases
    from upi_shield.scorer import FraudShield

    hist = pd.read_csv(DATA, parse_dates=["timestamp"])
    shield = FraudShield(MODEL)
    shield.warm_up(hist)
    _, cases = make_cases(hist)
    results = {name: shield.score(t, commit=False) for name, t in cases.items()}
    assert results["Normal payment to a friend"]["decision"] == "APPROVE"
    for name in ["Fake refund collect request", "SIM-swap account takeover", "Fake QR shop"]:
        r = results[name]
        assert r["decision"] in ("BLOCK", "STEP_UP")
        assert r["reasons"], name
        assert r["latency_ms"] < 200
