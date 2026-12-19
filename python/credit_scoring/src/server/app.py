from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import time

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from src.inference import CreditScoringPredictor
from src.server.schemas import CreditRiskInput, CreditRiskOutput


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

def _default_tracking_uri() -> str:
    """Resuelve la URI local de MLflow solo si no se pasó MLFLOW_TRACKING_URI."""
    parents = Path(__file__).resolve().parents
    if len(parents) > 4:
        return f"sqlite:///{parents[4] / '.mlflow' / 'mlflow.db'}"
    return f"sqlite:///{Path.cwd() / '.mlflow' / 'mlflow.db'}"


def _build_predictor_from_env() -> CreditScoringPredictor:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or _default_tracking_uri()
    model_name = os.getenv("MODEL_NAME", "credit_scoring_mlp")
    alias = os.getenv("MODEL_ALIAS", "champion")
    threshold = float(os.getenv("PREDICTION_THRESHOLD", "0.70"))

    logger.info("Cargando modelo %s@%s desde MLflow...", model_name, alias)
    return CreditScoringPredictor.from_mlflow(
        tracking_uri=tracking_uri,
        model_name=model_name,
        alias=alias,
        threshold=threshold,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = _build_predictor_from_env()
    logger.info("Predictor listo: %s", app.state.predictor.model_metadata)
    yield


app = FastAPI(
    title="API de Inferencia para Scoring de Crédito",
    description="Microservicio para predecir riesgo crediticio usando PyTorch + MLflow.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost", "http://localhost:8080"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_predictor(request: Request) -> CreditScoringPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="El modelo no está cargado.")
    return predictor


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirige a la documentación interactiva OpenAPI."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["Sistema"])
def health(predictor: CreditScoringPredictor = Depends(get_predictor)) -> dict:
    """Verifica el estado del servicio y la versión del modelo activo."""
    return {
        "status": "ok",
        "model": predictor.model_metadata,
        "threshold": predictor.threshold,
    }


@app.post(
    "/predict",
    response_model=CreditRiskOutput,
    tags=["Predicciones"],
    summary="Predice riesgo crediticio (good / bad)",
)
def predict_credit_risk(
    payload: CreditRiskInput,
    predictor: CreditScoringPredictor = Depends(get_predictor),
) -> CreditRiskOutput:
    """Recibe atributos validados de un solicitante y devuelve probabilidades y decisión."""
    start = time.perf_counter()
    try:
        result = predictor.predict_one(payload)
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "Predicción completada | risk=%s | version=%s | latency_ms=%.2f",
            result.risk_label,
            predictor.model_metadata.get("version"),
            elapsed_ms,
        )
        return result
    except Exception:
        logger.exception("Error interno durante la predicción.")
        raise HTTPException(
            status_code=500,
            detail="Ocurrió un error interno al procesar la predicción.",
        )
