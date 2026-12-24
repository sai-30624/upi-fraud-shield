# 🛡️ UPI Fraud Shield

**Real-time, explainable fraud detection for UPI payments, with customer alerts in English, Hindi and Telugu.**

UPI processes billions of payments a month, and scams such as fake "refund" collect requests,
SIM-swap takeovers and fake QR shops are rising with it. UPI Fraud Shield scores every payment
in under 10 ms and decides **APPROVE**, **VERIFY** (step-up check) or **BLOCK**. It also tells
the customer *why* in their own language:

```
Payment blocked to protect you
• Amount ₹9,999 is 17.8x your usual payment
• First payment to this UPI ID
• This is a collect request: you are SENDING money, not receiving it
Never share your UPI PIN or OTP. You never need a PIN to receive money.

మీ భద్రత కోసం చెల్లింపు నిలిపివేయబడింది
• మొత్తం ₹9,999 మీ సాధారణ చెల్లింపుకు 17.8 రెట్లు
• ఈ UPI IDకి మొదటిసారి చెల్లింపు
• ఇది కలెక్ట్ రిక్వెస్ట్: మీరు డబ్బు పంపుతున్నారు, అందుకోవడం లేదు
```

## Results (unseen test period: last 12 of 60 days)

| Metric | Result |
| --- | --- |
| Fraud payments blocked or sent to verification | **94.6%** |
| Fraud money stopped | **95.3%** (₹38.4 lakh of ₹40.3 lakh) |
| Genuine payments wrongly blocked | **0.08%** (plus 0.2% asked to verify) |
| Blocked payments that really were fraud | **89.3%** |
| PR-AUC (best model) | **0.96** |
| Latency: score + explanation | **~8 ms** per payment |

Detection by fraud type: collect-request scams, fake QR shops and test-then-drain attacks 100%,
account takeover 96%, impersonation ("it's your cousin, new number") 21%. Impersonation looks almost
exactly like a normal payment, which is why banks also need awareness campaigns; the alert text is part of that.

![PR curves](reports/pr_curves.png)
![Detection by fraud type](reports/detection_by_fraud_type.png)

## What makes it different

- **India-specific fraud patterns.** It covers five real scam types: SIM-swap takeover, fake-refund collect requests, fake QR merchants, money-mule accounts and small "test" payments before a large theft.
- **Explainable decisions.** Every flag comes with reason codes. They come from a "what if this looked normal?" test on each signal group, measured in log-odds, so the reasons hold even when fraud risk is near 100%.
- **Alerts in English, Hindi and Telugu**, plus safety advice.
- **Same features in training and live use.** One `FeatureState` class replays history for training and serves live scoring, so there is no training/serving skew.
- **Thresholds chosen by money, not accuracy.** BLOCK needs at least 80% precision. VERIFY is set where the money saved most exceeds the friction cost for genuine users.
- **Honest evaluation.** It uses a time-based split (no learning from the future), PR-AUC for 0.56% class imbalance, and 4 models compared. Adding an Isolation Forest anomaly score was tested and did *not* help (PR-AUC 0.86 vs 0.96), so it was left out.

## Architecture

```
 UPI payment ──► FastAPI /score ──► FeatureState (per-customer history: devices, payees,
                                     home city, 1h/24h velocity, receiver fan-in)
                                          │ 21 real-time features
                                          ▼
                                  Gradient Boosting model ──► risk score 0-100
                                          │
                       ┌──────────────────┼──────────────────┐
                    APPROVE            VERIFY              BLOCK
                                          │
                              Reason codes ──► alerts in EN / HI / TE
```

## Features used (21)

| Group | Features |
| --- | --- |
| Amount | amount, log amount, amount vs. customer's average |
| Device and location | new device, number of known devices, distance from home city (haversine) |
| Payee | first payment to this UPI ID, receiver account age, receiver is merchant |
| Velocity | payments in last 1 h / 24 h, amount sent in last 1 h, minutes since last payment |
| Mule detection | number of different people who paid this receiver in 24 h |
| Behaviour | hour, night-time flag, wrong PIN attempts, transaction type (P2P / QR / collect) |

## Model comparison

| Model | Validation PR-AUC | Test PR-AUC | Test ROC-AUC |
| --- | --- | --- | --- |
| Logistic Regression | 0.846 | 0.879 | 0.996 |
| Random Forest | 0.978 | 0.961 | 0.993 |
| **Gradient Boosting (selected)** | **0.984** | **0.959** | **0.998** |
| Gradient Boosting + Isolation Forest | 0.848 | 0.862 | 0.955 |

The model is selected on validation PR-AUC, never on the test set.

## Run it

```bash
pip install -r requirements.txt
export PYTHONPATH=src            # Windows PowerShell: $env:PYTHONPATH="src"

python -m upi_shield.simulate    # 1. generate ~170,000 UPI transactions
python -m upi_shield.train       # 2. train, compare models, save model + reports/
python -m upi_shield.demo        # 3. see 4 scenarios scored in the terminal
python -m pytest -q              # 4. run tests

uvicorn api.main:app --reload    # REST API  -> http://127.0.0.1:8000/docs
streamlit run app/dashboard.py   # dashboard -> http://localhost:8501
```

Or with Docker: `docker build -t upi-fraud-shield . && docker run -p 8000:8000 upi-fraud-shield`

### API example

```bash
curl -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" -d '{
  "sender": "user12@okaxis", "receiver": "refund.helpdesk@ybl", "amount": 9999,
  "txn_type": "COLLECT", "device_id": "dev12_0", "city": "Guntur",
  "lat": 16.307, "lon": 80.436, "receiver_account_age_days": 4 }'
```

Returns `decision`, `risk_score`, `fraud_probability`, `reasons` and `alert` (en / hi / te).

## Dashboard

- **Try a payment:** pick a scam scenario or edit any field (amount, device, city, hour, PIN attempts) and see the decision, reasons and alerts.
- **Live monitor:** replay thousands of unseen payments and watch frauds get caught.
- **Model report:** metrics, model comparison and charts.

## Project structure

```
src/upi_shield/
  simulate.py   synthetic UPI network with 5 fraud patterns
  features.py   real-time feature store (shared by training and serving)
  model.py      model wrapper + reason-code explanations
  train.py      time split, model comparison, cost-based thresholds, reports
  scorer.py     FraudShield: one payment in -> decision, reasons, alerts out
  alerts.py     English / Hindi / Telugu messages
  demo.py       ready-made scam scenarios
api/main.py     FastAPI service
app/dashboard.py Streamlit dashboard
tests/          pytest suite
docs/aws_deployment.md  AWS App Runner and SageMaker deployment
```

## Limitations and next steps

- Data is **synthetic**: real UPI fraud data is not public. The simulator copies real scam patterns, but real-world numbers will be lower.
- The feature store is in memory. Production would use Redis / SageMaker Feature Store (see `docs/aws_deployment.md`).
- Next: a graph model of the payment network to find mule rings, and an LLM that reads the scam message a user received.

## Author

K Sri Sai Ram Reddy · [GitHub @sai-30624](https://github.com/sai-30624)
