from pathlib import Path

import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.inference import CreditScoringPredictor
from src.processing.preprocessing import build_preprocessor


MLFLOW_DB = Path(__file__).resolve().parents[3] / ".mlflow" / "mlflow.db"


class ConstantLogitModel(nn.Module):
    """Modelo determinista para probar probabilidades y umbral sin aleatoriedad."""

    def __init__(self, logit: float) -> None:
        super().__init__()
        self.logit = logit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0], 1), self.logit, dtype=torch.float32, device=x.device)


@pytest.fixture
def sample_clients() -> list[dict]:
    return [
        {
            "Age": 35, "Sex": "male", "Job": 2, "Housing": "own",
            "Saving accounts": "moderate", "Checking account": None,
            "Credit amount": 2500, "Duration": 12, "Purpose": "car",
        },
        {
            "Age": 24, "Sex": "female", "Job": 1, "Housing": "rent",
            "Saving accounts": "little", "Checking account": "little",
            "Credit amount": 9000, "Duration": 36, "Purpose": "education",
        },
    ]


@pytest.fixture
def fitted_preprocessor(sample_clients):
    prep = build_preprocessor()
    prep.fit(pd.DataFrame(sample_clients))
    return prep


def test_predict_good_above_threshold(fitted_preprocessor, sample_clients):
    # sigmoid(2.0) ~= 0.8808 >= 0.70 -> good (1)
    predictor = CreditScoringPredictor(
        model=ConstantLogitModel(logit=2.0),
        preprocessor=fitted_preprocessor,
        threshold=0.70,
    )
    out = predictor.predict_one(sample_clients[0])

    assert out.risk_label == "good"
    assert out.risk_code == 1
    assert out.prob_good == pytest.approx(1.0 - out.prob_bad)
    assert out.prob_good >= 0.70


def test_predict_bad_below_threshold(fitted_preprocessor, sample_clients):
    # sigmoid(0.0) == 0.50 < 0.70 -> bad (0)
    predictor = CreditScoringPredictor(
        model=ConstantLogitModel(logit=0.0),
        preprocessor=fitted_preprocessor,
        threshold=0.70,
    )
    out = predictor.predict_one(sample_clients[0])

    assert out.risk_label == "bad"
    assert out.risk_code == 0
    assert out.prob_good == pytest.approx(0.5)
    assert out.prob_bad == pytest.approx(0.5)


def test_single_client_works_with_batch_norm(fitted_preprocessor, sample_clients):
    n_features = fitted_preprocessor.transform(pd.DataFrame(sample_clients)).shape[1]
    model_with_bn = nn.Sequential(
        nn.Linear(n_features, 8),
        nn.BatchNorm1d(8),
        nn.ReLU(),
        nn.Linear(8, 1),
    )
    predictor = CreditScoringPredictor(
        model=model_with_bn,
        preprocessor=fitted_preprocessor,
        threshold=0.70,
    )
    out = predictor.predict_one(sample_clients[0])

    assert 0.0 <= out.prob_good <= 1.0
    assert out.prob_good + out.prob_bad == pytest.approx(1.0)


def test_empty_batch_raises_value_error(fitted_preprocessor):
    predictor = CreditScoringPredictor(
        model=ConstantLogitModel(logit=0.0),
        preprocessor=fitted_preprocessor,
    )
    with pytest.raises(ValueError):
        predictor.predict_batch([])


@pytest.mark.skipif(not MLFLOW_DB.exists(), reason="Base de datos de MLflow no encontrada")
def test_integration_from_mlflow_champion(sample_clients):
    uri = f"sqlite:///{MLFLOW_DB}"
    predictor = CreditScoringPredictor.from_mlflow(tracking_uri=uri, threshold=0.70)
    results = predictor.predict_batch(sample_clients)

    assert predictor.model_metadata["alias"] == "champion"
    assert len(results) == len(sample_clients)
    for out in results:
        assert 0.0 <= out.prob_good <= 1.0
        assert out.prob_good + out.prob_bad == pytest.approx(1.0)
        assert out.risk_label in {"good", "bad"}
