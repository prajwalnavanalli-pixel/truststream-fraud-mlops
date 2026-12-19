from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
from scipy.stats import ks_2samp
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
app = FastAPI(title="TrustStream — Real-Time Fraud & Drift MLOps", version="1.0.0")
_STATE = {"scored_total": 0, "drift_alerts": 0}


class Transaction(BaseModel):
    amount: float = Field(ge=0)
    tx_velocity_1h: int = Field(ge=0)
    device_degree: int = Field(ge=1)
    ip_risk_score: float = Field(ge=0.0, le=1.0)
    geo_distance_km: float = Field(ge=0.0)


class DriftBatch(BaseModel):
    rows: list[list[float]] = Field(min_length=5, max_length=1000)


def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0, 1, bins + 1)
    breaks = np.unique(np.quantile(expected, quantiles))
    if len(breaks) < 3:
        return 0.0
    exp_pct = np.histogram(expected, bins=breaks)[0] / max(len(expected), 1)
    act_pct = np.histogram(actual, bins=breaks)[0] / max(len(actual), 1)
    exp_pct = np.clip(exp_pct, 1e-4, 1.0)
    act_pct = np.clip(act_pct, 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": (ARTIFACTS / "fraud_model.joblib").exists()}


@app.get("/registry")
def registry():
    p = ARTIFACTS / "registry.json"
    if not p.exists():
        raise HTTPException(503, "Run `python train.py` first.")
    return json.loads(p.read_text(encoding="utf-8"))


@app.post("/score")
def score(tx: Transaction):
    p = ARTIFACTS / "fraud_model.joblib"
    if not p.exists():
        raise HTTPException(503, "Run `python train.py` first.")
    model = joblib.load(p)
    row = [[tx.amount, tx.tx_velocity_1h, tx.device_degree, tx.ip_risk_score, tx.geo_distance_km]]
    prob = float(model.predict_proba(row)[0, 1])
    _STATE["scored_total"] += 1
    decision = "block" if prob >= 0.70 else "review" if prob >= 0.35 else "allow"
    return {"fraud_probability": round(prob, 4), "decision": decision}


@app.post("/drift")
def check_drift(batch: DriftBatch):
    ref_path = ARTIFACTS / "reference.npz"
    if not ref_path.exists():
        raise HTTPException(503, "Run `python train.py` first.")
    ref = np.load(ref_path)["X"]
    cur = np.asarray(batch.rows, dtype=float)
    if cur.ndim != 2 or cur.shape[1] != ref.shape[1]:
        raise HTTPException(422, f"Expected {ref.shape[1]} features per row.")
    report = []
    any_drift = False
    for i in range(ref.shape[1]):
        ks = ks_2samp(ref[:, i], cur[:, i])
        psi = _psi(ref[:, i], cur[:, i])
        drifted = bool(psi >= 0.2 or ks.pvalue < 0.01)
        any_drift = any_drift or drifted
        report.append({"feature_idx": i, "psi": round(psi, 4), "ks_pvalue": round(float(ks.pvalue), 6), "drifted": drifted})
    if any_drift:
        _STATE["drift_alerts"] += 1
    return {"retrain_recommended": any_drift, "features": report}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    return (
        f"truststream_scored_total {_STATE['scored_total']}\n"
        f"truststream_drift_alerts_total {_STATE['drift_alerts']}\n"
    )
