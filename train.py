from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def train_and_register() -> dict:
    rng = np.random.default_rng(42)
    n = 4000
    amount = rng.lognormal(mean=4.2, sigma=1.1, size=n)
    tx_velocity_1h = rng.poisson(lam=1.8, size=n)
    device_degree = rng.integers(1, 9, size=n)  # graph feature: accounts sharing device
    ip_risk_score = rng.beta(2, 6, size=n)
    geo_distance_km = rng.exponential(scale=80.0, size=n)

    logits = (
        0.004 * amount
        + 0.48 * tx_velocity_1h
        + 0.35 * (device_degree >= 5).astype(float)
        + 2.4 * ip_risk_score
        + 0.003 * geo_distance_km
        - 4.3
    )
    prob = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < prob).astype(int)
    X = np.column_stack([amount, tx_velocity_1h, device_degree, ip_risk_score, geo_distance_km])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    model = GradientBoostingClassifier(random_state=42, max_depth=3, n_estimators=120)
    model.fit(X_train, y_train)
    preds = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model_version": "gbdt-v1.0",
        "dataset": "synthetic_fraud_graph_features",
        "fraud_rate": round(float(y.mean()), 4),
        "pr_auc": round(float(average_precision_score(y_test, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, preds)), 4),
        "features": ["amount", "tx_velocity_1h", "device_degree", "ip_risk_score", "geo_distance_km"],
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS / "fraud_model.joblib")
    np.savez(ARTIFACTS / "reference.npz", X=X_train)
    (ARTIFACTS / "registry.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(train_and_register(), indent=2))
