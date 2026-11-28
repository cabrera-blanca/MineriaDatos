"""Pruebas de integración con el modelo real exportado.

En desarrollo se omiten si faltan el modelo o los datos. Para aceptar una entrega o release se ejecutan con
REQUIRE_REAL_MODEL=1, y entonces su ausencia hace fallar las pruebas en lugar de omitirlas.
"""
import json
import os
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.features.preprocessing import FEATURES
from src.inference.predictor import META_FILE, MODEL_FILE, ChurnPredictor

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
SCORING = ROOT / "data" / "scoring" / "scoring_batch.csv"
EXAMPLE = ROOT / "examples" / "predict_request_valid.json"
REQUIRED = os.getenv("REQUIRE_REAL_MODEL") == "1"


def require(path: Path) -> None:
    if path.exists():
        return
    message = f"falta {path.relative_to(ROOT).as_posix()} (ejecutar `dvc pull`)"
    if REQUIRED:
        pytest.fail(message)
    pytest.skip(message)


@pytest.fixture
def real_model_dir():
    require(MODEL_DIR / MODEL_FILE)
    require(MODEL_DIR / META_FILE)
    return MODEL_DIR


def test_real_model_loads_and_has_lineage(real_model_dir):
    predictor = ChurnPredictor.load(real_model_dir)
    assert predictor.model_version
    for key in ("source_run_id", "data_md5", "git_commit", "threshold"):
        assert key in predictor.meta


def test_real_model_scores_the_scoring_batch(real_model_dir):
    require(SCORING)
    predictor = ChurnPredictor.load(real_model_dir)
    batch = pd.read_csv(SCORING)
    results = [predictor.predict(row[FEATURES].to_dict()) for _, row in batch.head(20).iterrows()]
    assert all(0 <= r["probability"] <= 1 for r in results)
    assert {r["risk_level"] for r in results} <= {"LOW", "MEDIUM", "HIGH"}


def test_api_serves_the_real_model(real_model_dir, monkeypatch):
    from app.main import app

    monkeypatch.setenv("MODEL_DIR", str(real_model_dir))
    meta = json.loads((real_model_dir / META_FILE).read_text(encoding="utf-8"))
    request = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    with TestClient(app) as client:
        health = client.get("/health")
        response = client.post("/predict", json=request)
    assert health.status_code == 200
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == meta["model_version"]
    assert 0 <= body["probability"] <= 1
    assert (body["prediction"] == "CHURN") == (body["probability"] >= meta["threshold"])
