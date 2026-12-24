"""Ready-made demo payments for one real customer from the history.

    python -m upi_shield.demo          # prints the decision and alerts for 4 scenarios
"""
from __future__ import annotations

import pandas as pd

from .simulate import CITIES


def pick_customer(history: pd.DataFrame) -> dict:
    legit = history[history.is_fraud == 0] if "is_fraud" in history else history
    counts = legit.groupby("sender").agg(n=("txn_id", "size"), devices=("device_id", "nunique"))
    home = legit.groupby("sender").city.agg(lambda c: c.mode()[0])
    ok = counts[(counts.n.between(30, 80)) & (counts.devices == 1)].index
    local = [s for s in ok.sort_values() if home[s] in ("Guntur", "Vijayawada", "Hyderabad")]
    sender = local[0] if local else ok.sort_values()[0]
    h = legit[legit.sender == sender]
    city = h.city.mode()[0]
    return {
        "sender": sender, "device_id": h.device_id.mode()[0], "city": city,
        "lat": CITIES[city][0], "lon": CITIES[city][1],
        "usual_amount": float(h.amount.median()),
        "friend": h[h.receiver_type == "person"].receiver.mode()[0],
        "last_ts": pd.Timestamp(h.timestamp.max()),
    }


def make_cases(history: pd.DataFrame) -> tuple[dict, dict]:
    c = pick_customer(history)
    day = (c["last_ts"] + pd.Timedelta(days=1)).normalize()
    base = dict(sender=c["sender"], device_id=c["device_id"], city=c["city"], lat=c["lat"], lon=c["lon"], pin_attempts=0)
    cases = {
        "Normal payment to a friend": {**base, "timestamp": day + pd.Timedelta(hours=14), "receiver": c["friend"],
                                       "receiver_type": "person", "amount": round(c["usual_amount"]), "txn_type": "P2P",
                                       "receiver_account_age_days": 700},
        "Fake refund collect request": {**base, "timestamp": day + pd.Timedelta(hours=16), "receiver": "refund.helpdesk@ybl",
                                        "receiver_type": "person", "amount": 9999, "txn_type": "COLLECT",
                                        "receiver_account_age_days": 4},
        "SIM-swap account takeover": {**base, "timestamp": day + pd.Timedelta(hours=2, minutes=30), "receiver": "acc90007@ybl",
                                      "receiver_type": "person", "amount": 45000, "txn_type": "P2P",
                                      "device_id": "unknown_android_7731", "city": "Jamtara",
                                      "lat": CITIES["Jamtara"][0], "lon": CITIES["Jamtara"][1], "pin_attempts": 2,
                                      "receiver_account_age_days": 9},
        "Fake QR shop": {**base, "timestamp": day + pd.Timedelta(hours=19), "receiver": "mega.sale.offers@ybl",
                         "receiver_type": "merchant", "amount": 4999, "txn_type": "P2M_QR",
                         "receiver_account_age_days": 6},
    }
    return c, cases


def main() -> None:
    from .scorer import FraudShield

    history = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
    shield = FraudShield()
    shield.warm_up(history)
    customer, cases = make_cases(history)
    print(f"Customer {customer['sender']} | home {customer['city']} | usual payment ₹{customer['usual_amount']:,.0f}\n")
    for name, txn in cases.items():
        r = shield.score(txn, commit=False)
        print(f"=== {name}: {r['decision']} (risk {r['risk_score']}/100, {r['latency_ms']} ms)")
        for lang in ("en", "hi", "te"):
            print(r["alert"][lang])
        print()


if __name__ == "__main__":
    main()
