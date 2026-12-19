from fastapi.testclient import TestClient
from train import train_and_register
from app.main import app


def test_train_score_and_drift():
    metrics = train_and_register()
    assert metrics["roc_auc"] > 0.70

    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["model_ready"] is True

    s = client.post("/score", json={
        "amount": 950.0,
        "tx_velocity_1h": 6,
        "device_degree": 7,
        "ip_risk_score": 0.85,
        "geo_distance_km": 420.0,
    })
    assert s.status_code == 200
    assert 0.0 <= s.json()["fraud_probability"] <= 1.0

    # Strongly shifted batch should trigger drift warning
    shifted = [[5000.0, 12, 8, 0.95, 1200.0]] * 25
    d = client.post("/drift", json={"rows": shifted})
    assert d.status_code == 200
    assert d.json()["retrain_recommended"] is True

    m = client.get("/metrics")
    assert m.status_code == 200 and "truststream_scored_total" in m.text
