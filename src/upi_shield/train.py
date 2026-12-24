"""Train, compare and save the fraud model.

    python -m upi_shield.train            # uses data/transactions.csv (generates it if missing)

Steps
1. Build real-time features by replaying all transactions in time order.
2. Time-based split: train = days 1-42, validation = days 43-48, test = days 49-60
   (a model must never learn from the future).
3. Compare 4 models on PR-AUC (the right metric when only ~1-2% is fraud).
4. Pick decision thresholds on validation by money saved, not accuracy.
5. Report everything on the untouched test period and save the model.
"""
from __future__ import annotations

import json
import os
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, build_features
from .model import GROUPS, ShieldModel
from .simulate import simulate

BLOCK_PRECISION = 0.80   # block only when at least 80% of blocked payments are fraud
STEP_UP_COST = 20.0      # ₹ friction cost of asking a genuine user for extra verification
STEP_UP_CATCH = 0.80     # share of fraud stopped by extra verification (face / callback)


def recall_at_fpr(y, p, fpr=0.005):
    thr = np.quantile(p[y == 0], 1 - fpr)
    return float((p[y == 1] >= thr).mean())


def choose_thresholds(y, p, amount):
    """BLOCK: lowest threshold whose precision is >= 80% on validation.
    STEP_UP: below that, the threshold that saves the most money after friction costs."""
    order = np.argsort(-p)
    ys, ps, amts = y[order], p[order], amount[order]
    tp, fp = np.cumsum(ys == 1), np.cumsum(ys == 0)
    precision = tp / (tp + fp)
    ok = np.where(precision >= BLOCK_PRECISION)[0]
    block = float(ps[ok.max()]) if len(ok) else float(ps[0])
    below = ps < block
    saved = np.cumsum(np.where(below & (ys == 1), STEP_UP_CATCH * amts, 0.0))
    cost = np.cumsum(np.where(below & (ys == 0), STEP_UP_COST, 0.0))
    net = saved - cost
    i = int(np.argmax(net))
    step = float(ps[i]) if net[i] > 0 and below[i] else block
    return {"block": block, "step_up": min(step, block)}


def main(data_path: str = "data/transactions.csv", out_dir: str = "models", report_dir: str = "reports"):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    if not os.path.exists(data_path):
        os.makedirs(os.path.dirname(data_path) or ".", exist_ok=True)
        simulate().to_csv(data_path, index=False)
    df = pd.read_csv(data_path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    print(f"Loaded {len(df):,} transactions, fraud rate {df.is_fraud.mean():.2%}")

    t0 = time.time()
    X, _ = build_features(df)
    print(f"Features built in {time.time() - t0:.1f}s")
    y = df["is_fraud"].to_numpy()
    day = (df["timestamp"] - df["timestamp"].min()).dt.days.to_numpy()
    tr, va, te = day < 42, (day >= 42) & (day < 48), day >= 48

    candidates = {
        "Logistic Regression": ShieldModel(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")), use_anomaly=False),
        "Random Forest": ShieldModel(RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=42), use_anomaly=False),
        "Gradient Boosting": ShieldModel(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=42), use_anomaly=False),
        "Gradient Boosting + Isolation Forest": ShieldModel(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=42), use_anomaly=True),
    }
    results, probs = [], {}
    for name, m in candidates.items():
        t0 = time.time()
        m.fit(X[tr], pd.Series(y[tr]))
        pv, pt = m.predict_proba(X[va]), m.predict_proba(X[te])
        probs[name] = (pv, pt)
        results.append({
            "model": name,
            "val_pr_auc": round(average_precision_score(y[va], pv), 4),
            "test_pr_auc": round(average_precision_score(y[te], pt), 4),
            "test_roc_auc": round(roc_auc_score(y[te], pt), 4),
            "test_recall_at_0.5pct_fpr": round(recall_at_fpr(y[te], pt), 4),
            "train_seconds": round(time.time() - t0, 1),
        })
        print(results[-1])
    res = pd.DataFrame(results)
    best_name = res.sort_values("val_pr_auc", ascending=False).iloc[0]["model"]
    best = candidates[best_name]
    pv, pt = probs[best_name]
    print("Best model (by validation PR-AUC):", best_name)

    amount = df["amount"].to_numpy()
    th = choose_thresholds(y[va], pv, amount[va])
    decision = np.where(pt >= th["block"], "BLOCK", np.where(pt >= th["step_up"], "STEP_UP", "APPROVE"))
    yt, at, ft = y[te], amount[te], df.loc[te, "fraud_type"].to_numpy()
    biz = {
        "thresholds": {k: round(v, 4) for k, v in th.items()},
        "test_transactions": int(te.sum()),
        "test_frauds": int(yt.sum()),
        "fraud_blocked_pct": round(float((decision[yt == 1] == "BLOCK").mean() * 100), 1),
        "fraud_blocked_or_verified_pct": round(float((decision[yt == 1] != "APPROVE").mean() * 100), 1),
        "genuine_blocked_pct": round(float((decision[yt == 0] == "BLOCK").mean() * 100), 3),
        "genuine_asked_to_verify_pct": round(float((decision[yt == 0] == "STEP_UP").mean() * 100), 2),
        "fraud_amount_total_inr": round(float(at[yt == 1].sum())),
        "fraud_amount_stopped_inr": round(float(at[(yt == 1) & (decision == "BLOCK")].sum()
                                                + STEP_UP_CATCH * at[(yt == 1) & (decision == "STEP_UP")].sum())),
        "alert_precision_block_pct": round(float((yt[decision == "BLOCK"] == 1).mean() * 100), 1),
    }
    biz["fraud_amount_stopped_pct"] = round(biz["fraud_amount_stopped_inr"] / max(biz["fraud_amount_total_inr"], 1) * 100, 1)
    by_type = (pd.DataFrame({"type": ft[yt == 1], "caught": decision[yt == 1] != "APPROVE"})
               .groupby("type")["caught"].agg(["count", "mean"]).rename(columns={"count": "frauds", "mean": "caught_rate"}))
    by_type["caught_rate"] = (by_type["caught_rate"] * 100).round(1)
    print(json.dumps(biz, indent=2))
    print(by_type)

    # latency of a single prediction + explanation
    x1 = X[te].iloc[[0]]
    t0 = time.time()
    for _ in range(50):
        best.predict_proba(x1)
        best.explain(x1)
    latency_ms = (time.time() - t0) / 50 * 1000

    # which signals matter most: shuffle each group on the test set, measure PR-AUC drop
    rng = np.random.default_rng(0)
    base_ap = average_precision_score(yt, pt)
    imp = {}
    for g, cols in GROUPS.items():
        Xs = X[te].copy()
        perm = rng.permutation(len(Xs))
        for c in cols:
            Xs[c] = Xs[c].to_numpy()[perm]
        imp[g] = base_ap - average_precision_score(yt, best.predict_proba(Xs))
    imp = dict(sorted(imp.items(), key=lambda kv: kv[1], reverse=True))

    # ---- charts ----
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (_, p) in probs.items():
        pr, rc, _ = precision_recall_curve(yt, p)
        ax.plot(rc, pr, label=f"{name} (AP={average_precision_score(yt, p):.3f})", lw=2 if name == best_name else 1.2)
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of alerts that are fraud)")
    ax.set_title("Precision-recall on unseen test period")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{report_dir}/pr_curves.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    names, vals = list(imp)[::-1], list(imp.values())[::-1]
    ax.barh(names, vals, color="#3b6fb6")
    ax.set_xlabel("Drop in PR-AUC when the signal is shuffled")
    ax.set_title("Which fraud signals matter most")
    fig.tight_layout()
    fig.savefig(f"{report_dir}/signal_importance.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    bt = by_type.sort_values("caught_rate")
    ax.barh(bt.index, bt["caught_rate"], color="#2e8b57")
    for i, (v, n) in enumerate(zip(bt["caught_rate"], bt["frauds"])):
        ax.text(v + 1, i, f"{v:.0f}% of {n}", va="center", fontsize=9)
    ax.set_xlim(0, 115)
    ax.set_xlabel("% of fraud payments blocked or sent to verification")
    ax.set_title("Detection by fraud type (test period)")
    fig.tight_layout()
    fig.savefig(f"{report_dir}/detection_by_fraud_type.png", dpi=130)
    plt.close(fig)

    metrics = {
        "best_model": best_name, "comparison": results, "business": biz,
        "by_fraud_type": by_type.reset_index().to_dict("records"),
        "signal_importance": {k: round(v, 4) for k, v in imp.items()},
        "latency_ms_predict_and_explain": round(latency_ms, 1),
        "data": {"transactions": len(df), "fraud_rate_pct": round(df.is_fraud.mean() * 100, 2),
                 "train": int(tr.sum()), "validation": int(va.sum()), "test": int(te.sum())},
    }
    with open(f"{report_dir}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    res.to_markdown(f"{report_dir}/model_comparison.md", index=False) if _has_tabulate() else res.to_csv(f"{report_dir}/model_comparison.csv", index=False)

    joblib.dump({"model": best, "thresholds": th, "features": FEATURES, "model_name": best_name}, f"{out_dir}/fraud_shield.joblib")
    print(f"Saved {out_dir}/fraud_shield.joblib; latency {latency_ms:.1f} ms")
    return metrics


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
