from fastapi.testclient import TestClient
import pytest

from src.server.app import app, get_predictor
from src.server.schemas import CreditRiskOutput

class FakePredictor:
    """Predictor ligero en memoria para probar la capa HTTP sin abrir MLflow"""

    def __init__(self) -> None:
        self.threshold = 0.70
        self.model_metadata = {
            "name_model": "credit_scoring_mlp",
            "alias": "champion",
            "version":1,
            "run_id":"test-run-id",
            "device":"cpu"
        }
    def predict_one(self,payload) -> CreditRiskOutput:
        return CreditRiskOutput(
            prob_good = 0.85,
            prob_bad = 0.15,
            risk_code = 1,
            risk_label="good",
            threshold=self.threshold
        )
class FailingPredictor(FakePredictor):
    """Simula un fallo interno inesperado durante la inferencia"""
    def predict_one(self, payload)-> CreditRiskOutput:
        raise RuntimeError("Detalle interno confidencial")


@pytest.fixture
def client():
    app.dependency_overrides[get_predictor] = lambda: FakePredictor()
    yield TestClient(app)
    app.dependency_overrides.clear()

@pytest.fixture
def valid_payload() -> dict:
    return {
        "Age": 35,
        "Sex": "male",
        "Job": 2,
        "Housing": "own",
        "Saving accounts": "moderate",
        "Checking account": None,
        "Credit amount": 2500,
        "Duration": 12,
        "Purpose": "car",
    }

def test_health_returns_ok_and_metadata(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["threshold"] == 0.70
    assert body["model"]["alias"] == "champion"

def test_predict_valid_payload_returns_200(client,valid_payload):
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prob_good"] == pytest.approx(0.85)
    assert body["prob_bad"] == pytest.approx(0.15)
    assert body["risk_code"] == 1
    assert body["risk_label"] == "good"
    assert body["threshold"] == 0.70

def test_predict_invalid_payload_return_422(client,valid_payload):
    bad_payload = {**valid_payload, "Age":-5}
    response = client.post("/predict", json=bad_payload)
    
    assert response.status_code == 422

def test_predict_internal_error_returns_generic_500(valid_payload):
    app.dependency_overrides[get_predictor] = lambda: FailingPredictor()
    try: 
        response = TestClient(app).post("/predict", json=valid_payload)
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 500
    assert "confidencial" not in response.json()["detail"]