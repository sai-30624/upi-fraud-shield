"""UPI Fraud Shield dashboard.

    streamlit run app/dashboard.py
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd
import streamlit as st

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from upi_shield.demo import make_cases  # noqa: E402
from upi_shield.scorer import FraudShield  # noqa: E402
from upi_shield.simulate import CITIES  # noqa: E402

st.set_page_config(page_title="UPI Fraud Shield", page_icon="🛡️", layout="wide")
COLORS = {"APPROVE": "#1e8e3e", "STEP_UP": "#e37400", "BLOCK": "#d93025"}
LABELS = {"APPROVE": "APPROVED", "STEP_UP": "VERIFY", "BLOCK": "BLOCKED"}


@st.cache_data
def load_history() -> pd.DataFrame:
    return pd.read_csv(os.path.join(ROOT, "data/transactions.csv"), parse_dates=["timestamp"])


@st.cache_resource
def load_shield(cutoff_days: int = 48) -> tuple[FraudShield, pd.DataFrame]:
    df = load_history()
    cut = df.timestamp.min() + pd.Timedelta(days=cutoff_days)
    shield = FraudShield(os.path.join(ROOT, "models/fraud_shield.joblib"))
    shield.warm_up(df[df.timestamp < cut])
    return shield, df[df.timestamp >= cut].reset_index(drop=True)


def decision_card(r: dict) -> None:
    color = COLORS[r["decision"]]
    st.markdown(
        f"<div style='padding:18px;border-radius:12px;background:{color}18;border:2px solid {color}'>"
        f"<div style='font-size:30px;font-weight:700;color:{color}'>{LABELS[r['decision']]}</div>"
        f"<div style='font-size:16px'>Risk score <b>{r['risk_score']}/100</b> · decided in {r['latency_ms']} ms</div></div>",
        unsafe_allow_html=True,
    )
    st.progress(r["risk_score"] / 100)
    if r["reasons"]:
        st.markdown("**Why:**")
        for x in r["reasons"]:
            st.markdown(f"- {x['text']}")
    tabs = st.tabs(["English", "हिन्दी", "తెలుగు"])
    for tab, lang in zip(tabs, ["en", "hi", "te"]):
        tab.code(r["alert"][lang], language=None)


shield, test_df = load_shield()
history = load_history()
customer, cases = make_cases(history[history.timestamp < test_df.timestamp.min()])

st.title("🛡️ UPI Fraud Shield")
st.caption("Real-time, explainable fraud detection for UPI payments, with alerts in English, Hindi and Telugu.")

tab_try, tab_live, tab_report = st.tabs(["Try a payment", "Live monitor", "Model report"])

with tab_try:
    st.write(f"Customer **{customer['sender']}** · home **{customer['city']}** · usual payment **₹{customer['usual_amount']:,.0f}**")
    preset = st.radio("Start from a scenario", list(cases), horizontal=True)
    c = cases[preset]
    with st.form("txn"):
        col1, col2, col3 = st.columns(3)
        amount = col1.number_input("Amount (₹)", min_value=1.0, value=float(c["amount"]), step=100.0)
        txn_type = col1.selectbox("Type", ["P2P", "P2M_QR", "COLLECT"], index=["P2P", "P2M_QR", "COLLECT"].index(c["txn_type"]))
        receiver = col2.text_input("Receiver UPI ID", c["receiver"])
        age = col2.number_input("Receiver account age (days)", min_value=0, value=int(c["receiver_account_age_days"]))
        city = col3.selectbox("Payment location", list(CITIES), index=list(CITIES).index(c["city"]))
        new_device = col3.checkbox("New / unknown device", value=c["device_id"] != customer["device_id"])
        col4, col5 = st.columns(2)
        hour = col4.slider("Hour of day", 0, 23, int(pd.Timestamp(c["timestamp"]).hour))
        pins = col5.slider("Wrong PIN attempts", 0, 3, int(c["pin_attempts"]))
        go = st.form_submit_button("Check payment", type="primary")
    if go:
        txn = {
            **c, "amount": amount, "txn_type": txn_type, "receiver": receiver,
            "receiver_type": "merchant" if txn_type == "P2M_QR" else c["receiver_type"],
            "receiver_account_age_days": age, "city": city, "lat": CITIES[city][0], "lon": CITIES[city][1],
            "device_id": "unknown_android_7731" if new_device else customer["device_id"],
            "pin_attempts": pins,
            "timestamp": pd.Timestamp(c["timestamp"]).normalize() + pd.Timedelta(hours=hour),
        }
        decision_card(shield.score(txn, commit=False))

with tab_live:
    st.write("Replays unseen transactions from the test period through the shield, one by one.")
    n = st.slider("Transactions to replay", 500, len(test_df), 3000, step=500)
    if st.button("Run replay"):
        live = FraudShield(os.path.join(ROOT, "models/fraud_shield.joblib"))  # fresh copy for each replay
        live.warm_up(history[history.timestamp < test_df.timestamp.min()])
        rows = []
        bar = st.progress(0.0)
        for i, t in enumerate(test_df.head(n).to_dict("records")):
            r = live.score(t)
            rows.append({"time": t["timestamp"], "sender": t["sender"], "receiver": t["receiver"],
                         "amount ₹": t["amount"], "type": t["txn_type"], "decision": r["decision"],
                         "risk": r["risk_score"], "actual": "FRAUD" if t["is_fraud"] else "genuine",
                         "why": "; ".join(x["text"] for x in r["reasons"])})
            if i % 200 == 0:
                bar.progress(i / n)
        bar.progress(1.0)
        out = pd.DataFrame(rows)
        m1, m2, m3, m4 = st.columns(4)
        fr = out[out.actual == "FRAUD"]
        m1.metric("Payments checked", f"{len(out):,}")
        m2.metric("Frauds caught", f"{(fr.decision != 'APPROVE').sum()} / {len(fr)}")
        m3.metric("Genuine payments blocked", f"{((out.actual == 'genuine') & (out.decision == 'BLOCK')).sum()}")
        m4.metric("Fraud money stopped", f"₹{fr[fr.decision != 'APPROVE']['amount ₹'].sum():,.0f}")
        st.dataframe(out[out.decision != "APPROVE"].sort_values("risk", ascending=False), use_container_width=True, hide_index=True)

with tab_report:
    path = os.path.join(ROOT, "reports/metrics.json")
    if os.path.exists(path):
        m = json.load(open(path))
        b = m["business"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Fraud stopped (test period)", f"{b['fraud_blocked_or_verified_pct']}%")
        c2.metric("Fraud money stopped", f"{b['fraud_amount_stopped_pct']}%")
        c3.metric("Genuine payments blocked", f"{b['genuine_blocked_pct']}%")
        c4.metric("Latency (score + explain)", f"{m['latency_ms_predict_and_explain']} ms")
        st.subheader("Model comparison")
        st.dataframe(pd.DataFrame(m["comparison"]), use_container_width=True, hide_index=True)
        for img in ["pr_curves.png", "detection_by_fraud_type.png", "signal_importance.png"]:
            st.image(os.path.join(ROOT, "reports", img))
    else:
        st.info("Run `python -m upi_shield.train` first.")
