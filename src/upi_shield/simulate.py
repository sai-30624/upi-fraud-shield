"""Synthetic UPI transaction simulator.

Real UPI fraud data is not public, so this module simulates a realistic
payment network: normal customer behaviour plus five fraud patterns that
are common in India (account takeover / SIM swap, fake-refund collect
requests, fake QR merchants, money-mule accounts and small "test"
payments before a large theft).

Usage:
    python -m upi_shield.simulate --users 3000 --days 60 --out data/transactions.csv
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

CITIES = {
    "Hyderabad": (17.385, 78.487), "Vijayawada": (16.506, 80.648),
    "Guntur": (16.307, 80.436), "Visakhapatnam": (17.687, 83.218),
    "Bengaluru": (12.972, 77.595), "Chennai": (13.083, 80.271),
    "Mumbai": (19.076, 72.878), "Delhi": (28.704, 77.102),
    "Kolkata": (22.573, 88.364), "Pune": (18.520, 73.857),
    "Jaipur": (26.912, 75.787), "Lucknow": (26.847, 80.947),
    "Jamtara": (23.963, 86.802), "Patna": (25.594, 85.138),
}
HOME_CITIES = [c for c in CITIES if c != "Jamtara"]
FRAUD_CITIES = ["Jamtara", "Patna", "Delhi", "Kolkata", "Jaipur"]
BANK_HANDLES = ["@okaxis", "@oksbi", "@okhdfcbank", "@ybl", "@paytm", "@ibl"]
START = datetime(2026, 9, 1)


@dataclass
class User:
    uid: int
    vpa: str
    city: str
    avg_amount: float
    active_hour: float
    devices: list[str]
    contacts: list[str] = field(default_factory=list)
    favourite_merchants: list[str] = field(default_factory=list)
    txn_rate: float = 0.8


def _vpa(rng, prefix: str, i: int) -> str:
    return f"{prefix}{i}{rng.choice(BANK_HANDLES)}"


def simulate(n_users: int = 3000, n_days: int = 60, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # --- receivers -----------------------------------------------------
    n_merchants = max(50, n_users // 10)
    merchants = {f"merchant{i}@okbizaxis": int(rng.integers(120, 2500)) for i in range(n_merchants)}
    # some genuine merchants are brand new (new shops, new vendors)
    for m in list(merchants)[: n_merchants // 5]:
        merchants[m] = int(rng.integers(1, 90))
    fake_merchants = {f"shop{i}.offers@ybl": int(rng.integers(1, 400)) for i in range(max(10, n_users // 150))}
    # mules: half are freshly opened, half are older hijacked / rented accounts
    mules = {_vpa(rng, "acc", 90000 + i): int(rng.integers(1, 30) if rng.random() < 0.5 else rng.integers(30, 1500))
             for i in range(max(30, n_users // 40))}
    receiver_age = {**merchants, **fake_merchants, **mules}

    # --- customers -----------------------------------------------------
    users: list[User] = []
    for i in range(n_users):
        n_dev = 1 if rng.random() < 0.8 else 2
        users.append(User(
            uid=i, vpa=_vpa(rng, "user", i), city=str(rng.choice(HOME_CITIES)),
            avg_amount=float(np.exp(rng.normal(6.3, 0.8))),  # median ~₹550
            active_hour=float(rng.normal(15, 3)) if rng.random() < 0.9 else float(rng.uniform(21, 27)) % 24,
            devices=[f"dev{i}_{d}" for d in range(n_dev)],
            txn_rate=float(rng.uniform(0.3, 1.6)),
        ))
    for u in users:
        u.contacts = [users[j].vpa for j in rng.choice(n_users, size=int(rng.integers(3, 12)), replace=False) if j != u.uid]
        u.favourite_merchants = list(rng.choice(list(merchants), size=int(rng.integers(3, 10)), replace=False))
        receiver_age.setdefault(u.vpa, int(rng.integers(60, 2000)))

    rows: list[dict] = []

    def add(ts, u: User, receiver, rtype, amount, ttype, device, city, pin_attempts=0, fraud=0, ftype="none"):
        lat, lon = CITIES[city]
        rows.append(dict(
            timestamp=ts, sender=u.vpa, receiver=receiver, receiver_type=rtype,
            amount=round(float(amount), 2), txn_type=ttype, device_id=device, city=city,
            lat=lat + rng.normal(0, 0.03), lon=lon + rng.normal(0, 0.03),
            pin_attempts=int(pin_attempts), receiver_account_age_days=int(receiver_age.get(receiver, 365)),
            is_fraud=fraud, fraud_type=ftype,
        ))

    # --- normal behaviour --------------------------------------------
    for u in users:
        for day in range(n_days):
            for _ in range(rng.poisson(u.txn_rate)):
                hour = float(np.clip(rng.normal(u.active_hour, 3.5), 0, 23.99))
                ts = START + timedelta(days=day, hours=hour)
                r = rng.random()
                if r < 0.55:
                    receiver, rtype, ttype = str(rng.choice(u.contacts)), "person", "P2P"
                elif r < 0.90:
                    receiver, rtype = str(rng.choice(u.favourite_merchants)), "merchant"
                    ttype = "P2M_QR" if rng.random() < 0.7 else "COLLECT"
                elif r < 0.97:  # legit new merchant
                    receiver, rtype = str(rng.choice(list(merchants))), "merchant"
                    ttype = "P2M_QR" if rng.random() < 0.8 else "COLLECT"
                else:  # legit new person
                    receiver, rtype, ttype = users[int(rng.integers(n_users))].vpa, "person", "P2P"
                amount = max(1, u.avg_amount * np.exp(rng.normal(0, 0.7)))
                if rng.random() < 0.02:  # occasional big legit purchase (rent, gadgets, fees)
                    amount *= rng.uniform(5, 40)
                device = u.devices[0] if rng.random() < 0.9 else u.devices[-1]
                if rng.random() < 0.004:  # legit phone change
                    new_dev = f"dev{u.uid}_{len(u.devices)}"
                    u.devices.append(new_dev)
                    device = new_dev
                city = u.city if rng.random() < 0.96 else str(rng.choice(HOME_CITIES))  # travel
                pin = 0 if rng.random() < 0.95 else 1
                add(ts, u, receiver, rtype, amount, ttype, device, city, pin)

    # --- fraud scenarios ---------------------------------------------
    victims = rng.choice(n_users, size=int(n_users * 0.15), replace=False)
    mule_list, fake_list = list(mules), list(fake_merchants)
    for vid in victims:
        u = users[int(vid)]
        day = int(rng.integers(3, n_days))
        scenario = rng.choice(["takeover", "collect_scam", "qr_scam", "test_then_drain", "impersonation"],
                              p=[0.25, 0.25, 0.2, 0.15, 0.15])
        if scenario in ("takeover", "test_then_drain"):
            hour = float(rng.choice([rng.uniform(0, 5), rng.uniform(5, 24)], p=[0.4, 0.6]))
            ts = START + timedelta(days=day, hours=hour)
            device = f"fraud_dev_{vid}"
            # local SIM-swap gangs operate from the victim's own city too
            city = str(rng.choice(FRAUD_CITIES)) if rng.random() < 0.6 else u.city
            if scenario == "test_then_drain":
                for k in range(int(rng.integers(2, 5))):
                    add(ts + timedelta(minutes=2 * k), u, str(rng.choice(mule_list)), "person",
                        rng.uniform(1, 10), "P2P", device, city, rng.integers(0, 3), 1, scenario)
                ts += timedelta(minutes=10)
            for k in range(int(rng.integers(1, 5))):
                amt = rng.uniform(5000, 95000) if rng.random() < 0.5 else u.avg_amount * rng.uniform(0.8, 6)
                add(ts + timedelta(minutes=float(rng.uniform(1, 8)) * k), u, str(rng.choice(mule_list)), "person",
                    amt, "P2P", device, city, rng.integers(0, 4), 1, scenario)
        elif scenario == "collect_scam":  # "you won a refund, enter PIN to receive"
            ts = START + timedelta(days=day, hours=float(rng.uniform(9, 21)))
            for k in range(int(rng.integers(1, 3))):
                add(ts + timedelta(minutes=5 * k), u, str(rng.choice(mule_list)), "person",
                    rng.uniform(1500, 30000), "COLLECT", u.devices[0], u.city, rng.integers(0, 2), 1, scenario)
        elif scenario == "impersonation":  # "Hi, it's your cousin, new number, send money urgently"
            ts = START + timedelta(days=day, hours=float(np.clip(rng.normal(u.active_hour, 3), 0, 23.9)))
            add(ts, u, users[int(rng.integers(n_users))].vpa, "person", u.avg_amount * rng.uniform(1, 8),
                "P2P", u.devices[0], u.city, 0, 1, scenario)
        else:  # fake QR merchant
            ts = START + timedelta(days=day, hours=float(rng.uniform(8, 22)))
            add(ts, u, str(rng.choice(fake_list)), "merchant", rng.uniform(999, 20000), "P2M_QR",
                u.devices[0], u.city, 0, 1, scenario)

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "txn_id", [f"T{i:07d}" for i in range(len(df))])
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic UPI transactions")
    p.add_argument("--users", type=int, default=3000)
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/transactions.csv")
    a = p.parse_args()
    df = simulate(a.users, a.days, a.seed)
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df):,} transactions, fraud rate {df.is_fraud.mean():.2%} -> {a.out}")
    print(df.fraud_type.value_counts().to_string())


if __name__ == "__main__":
    main()
