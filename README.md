# TrustStream — Real-Time Fraud Intelligence + Drift MLOps (Flagship F4)

Includes synthetic transaction graph-degree & velocity features, **GradientBoosting** training with **PR-AUC / ROC-AUC**, **KS-test + Population Stability Index (PSI)** drift detection, model registry JSON, and Prometheus `/metrics`.

## Run
```powershell
pip install -r requirements.txt
python train.py
uvicorn app.main:app --reload --port 8002
```
Upgrade path for production F4: add Kafka/Redpanda ingestion, Feast+Redis feature store, PyTorch Geometric (GraphSAGE), MLflow registry, and Airflow retraining DAG.
