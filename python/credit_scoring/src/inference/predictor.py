from typing import Any

import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.server.schemas import CreditRiskInput, CreditRiskOutput


def prepare_inference_model(model: Any) -> nn.Module:
    """Deja el modelo listo para inferencia (compatible con nn.Module y MLflow pt2)."""
    if hasattr(torch, "export") and isinstance(model, torch.export.ExportedProgram):
        model = model.module()

    if not isinstance(model, nn.Module):
        raise TypeError(f"Se esperaba torch.nn.Module, recibido: {type(model)}")

    if isinstance(model, torch.fx.GraphModule):
        try:
            model.eval()
        except NotImplementedError:
            pass
    else:
        model.eval()

    return model


class CreditScoringPredictor:
    """Servicio de inferencia para riesgo crediticio (0=bad, 1=good)."""

    def __init__(
        self,
        model: Any,
        preprocessor: Any,
        threshold: float = 0.70,
        device: str = "cpu",
        model_metadata: dict[str, Any] | None = None,
    ) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold debe estar en (0, 1), recibido: {threshold}")

        self.device = torch.device(device)
        self.model = prepare_inference_model(model).to(self.device)
        self.preprocessor = preprocessor
        self.threshold = float(threshold)
        self.model_metadata = model_metadata or {}

    @classmethod
    def from_mlflow(
        cls,
        tracking_uri: str,
        model_name: str = "credit_scoring_mlp",
        alias: str = "champion",
        preprocessor_artifact_path: str = "preprocessing/preprocessor.joblib",
        threshold: float = 0.70,
        device: str = "cpu",
    ) -> "CreditScoringPredictor":
        """Carga atómicamente el modelo y preprocesador del mismo run_id en MLflow."""
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        mv = client.get_model_version_by_alias(model_name, alias)

        model = mlflow.pytorch.load_model(f"models:/{model_name}/{mv.version}")

        prep_path = mlflow.artifacts.download_artifacts(
            run_id=mv.run_id,
            artifact_path=preprocessor_artifact_path,
            tracking_uri=tracking_uri,
        )
        preprocessor = joblib.load(prep_path)

        metadata = {
            "model_name": model_name,
            "alias": alias,
            "version": mv.version,
            "run_id": mv.run_id,
            "device": str(torch.device(device)),
        }
        return cls(
            model=model,
            preprocessor=preprocessor,
            threshold=threshold,
            device=device,
            model_metadata=metadata,
        )

    def predict_batch(
        self, clients: list[CreditRiskInput | dict[str, Any]]
    ) -> list[CreditRiskOutput]:
        """Valida con Pydantic, preprocesa y devuelve probabilidades y decisión."""
        if not clients:
            raise ValueError("La lista de clientes no puede estar vacía.")

        validated = [
            c if isinstance(c, CreditRiskInput) else CreditRiskInput.model_validate(c)
            for c in clients
        ]
        df = pd.DataFrame([c.model_dump(mode ="json",by_alias=True) for c in validated])

        X = self.preprocessor.transform(df)
        if hasattr(X, "toarray"):
            X = X.toarray()
        X_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(self.device)

        with torch.inference_mode():
            logits = self.model(X_tensor).reshape(-1)

        probs_good = torch.sigmoid(logits).detach().cpu().numpy()

        results: list[CreditRiskOutput] = []
        for p in probs_good:
            prob_good = float(p)
            prob_bad = 1.0 - prob_good
            is_good = prob_good >= self.threshold
            results.append(
                CreditRiskOutput(
                    prob_good=prob_good,
                    prob_bad=prob_bad,
                    risk_code=1 if is_good else 0,
                    risk_label="good" if is_good else "bad",
                    threshold=self.threshold,
                )
            )
        return results

    def predict_one(self, client: CreditRiskInput | dict[str, Any]) -> CreditRiskOutput:
        """Atajo para predecir un único cliente."""
        return self.predict_batch([client])[0]
