# Credit Scoring MLOps Service (PyTorch + MLflow + FastAPI + Docker)

Microservicio de scoring crediticio construido con prácticas de ingeniería de MLOps de extremo a extremo: preprocesamiento reproducible sin *data leakage*, entrenamiento parametrizado por YAML, seguimiento y registro de modelos con MLflow, inferencia desacoplada con contratos Pydantic, pruebas automatizadas con `pytest`, API REST con FastAPI y empaquetado en Docker multietapa.

> Proyecto de portafolio inspirado en la arquitectura de referencia de `AprendeIngenia/deep_learning_services`, extendido con evaluación desacoplada orientada a costo de negocio, MLflow Model Registry (`@champion`), contratos Pydantic v2, pruebas unitarias/integración y contenedor Docker con usuario no privilegiado.

---

## Arquitectura del proyecto

```text
servicios_deep_learning/
├── container-images/
│   └── credit_scoring_service/
│       ├── Dockerfile                 # Imagen multietapa (python:3.12-slim + PyTorch CPU + appuser)
│       └── Dockerfile.dockerignore
└── python/
    └── credit_scoring/
        ├── config/training/experiments/  # Experimentos reproducibles en YAML (01 a 04)
        ├── src/
        │   ├── processing/            # Carga de datos y pipeline de preprocesamiento sin leakage
        │   ├── training/              # CreditScoringMLP, train.py (--config) y evaluation.py
        │   ├── inference/             # CreditScoringPredictor desacoplado (from_mlflow)
        │   └── server/                # Contratos Pydantic (schemas.py) y API FastAPI (app.py)
        ├── tests/                     # 21 pruebas (contratos, predictor unitario/integración y API)
        ├── requirements.txt           # Dependencias ligeras solo para inferencia y API
        └── requirements_training.txt  # Dependencias de entrenamiento y testing
```

---

## Datos, modelado y criterio de negocio

- **Dataset:** German Credit Risk (`1,000` registros, `9` variables originales → `29` features transformadas).
- **Codificación del objetivo (`Risk`):** `0 = bad` (30 %, alto riesgo de impago), `1 = good` (70 %, buen pagador).
- **Partición sin fuga de datos:** split estratificado `60 / 20 / 20` (`random_state=42`) → `600` train, `200` validación, `200` test sellado. El preprocesador (`StandardScaler` + imputación + `OneHotEncoder`) se ajusta únicamente sobre `train` y se serializa junto al modelo en el mismo `run_id` de MLflow.
- **Umbral de decisión (`0.70`):** aprobar un mal pagador (`FP`) cuesta mucho más que rechazar un buen cliente (`FN`). Usando una función de costo asimétrica **5:1 (`5*FP + FN`)**, se calibró el umbral en **`0.70`** (clasifica como `good` solo si $P(\text{good}) \ge 0.70$).

### Comparación de experimentos en validación (`n = 200`, Early Stopping)

| Experimento | Arquitectura / Optimizador | `val_loss` | `ROC-AUC` | Mejor costo 5:1 |
| :--- | :--- | :---: | :---: | :---: |
| `01-baseline-sgd-32-16` | `[32, 16]` ReLU + SGD | 0.4935 | 0.8019 | 91 |
| `02-mlp-64-32-adam` | `[64, 32]` Drop 0.2, ReLU + Adam | 0.4937 | 0.8015 | 93 |
| **`03-mlp-64-32-16-bn-dropout` (`@champion`)** | **`[64, 32, 16]` BN + Drop 0.25, LeakyReLU + AdamW** | **0.4876** | **0.8064** | **85** (umbral `0.70`) |
| `04-mlp-32-16-gelu-adamw` | `[32, 16]` BN + Drop 0.15, GELU + AdamW | 0.4955 | 0.7961 | 91 |

### Evaluación final en `test` sellado (`models:/credit_scoring_mlp@champion`, `n = 200`, umbral `0.70`)

- **Loss:** `0.5321` | **Accuracy:** `0.6700` | **ROC-AUC:** `0.7507`
- **Clase `bad (0)`:** precision `0.469` | recall `0.750` | F1 `0.577`
- **Clase `good (1)`:** precision `0.856` | recall `0.636` | F1 `0.730`
- **Matriz de confusión:** `TN = 45`, `FP = 15`, `FN = 51`, `TP = 89` → **Costo 5:1 = `126`** (frente a `300` de la línea base trivial de aprobar a todos).

---

## Cómo ejecutar el proyecto localmente

### 1. Instalar dependencias (desarrollo y entrenamiento)
```bash
cd python/credit_scoring
python3 -m venv .venv
.venv/bin/pip install -r requirements_training.txt
```

### 2. Entrenar un experimento y abrir MLflow UI
```bash
# Desde python/credit_scoring
.venv/bin/python src/training/train.py --config config/training/experiments/03-mlp-64-32-16-bn-dropout.yaml

# Desde la raíz del repositorio
python/credit_scoring/.venv/bin/mlflow ui --backend-store-uri sqlite:///.mlflow/mlflow.db
```

### 3. Ejecutar pruebas automatizadas (`pytest`)
```bash
# Desde python/credit_scoring
.venv/bin/python -m pytest -v
```
Ejecuta **21 pruebas**: validación de esquemas Pydantic (`test_schemas.py`), inferencia unitaria e integración con `@champion` (`test_predictor.py`) y endpoints HTTP con `TestClient` (`test_api.py`).

### 4. Levantar la API localmente (FastAPI)
```bash
# Desde python/credit_scoring
.venv/bin/uvicorn src.server.app:app --reload
```
Abre `http://127.0.0.1:8000/docs` para probar `GET /health` y `POST /predict`.

Ejemplo con `curl`:
```bash
curl -X POST "[http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict)" \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 35,
    "Sex": "male",
    "Job": 2,
    "Housing": "own",
    "Saving accounts": "moderate",
    "Checking account": null,
    "Credit amount": 2500,
    "Duration": 12,
    "Purpose": "car"
  }'
```

---

## Ejecución con Docker

Construir la imagen multietapa desde la **raíz del repositorio**:
```bash
docker build \
  -f container-images/credit_scoring_service/Dockerfile \
  -t credit-scoring-api:local \
  .
```

Levantar el contenedor conectado al MLflow local (montado en solo lectura `:ro`):
```bash
docker run --rm \
  --name credit-scoring-api \
  -p 8000:8080 \
  -v "$(pwd)/.mlflow:/mlflow_store:ro" \
  -v "$(pwd)/python/credit_scoring/mlruns:$(pwd)/python/credit_scoring/mlruns:ro" \
  -e MLFLOW_TRACKING_URI="sqlite:////mlflow_store/mlflow.db" \
  -e MODEL_NAME="credit_scoring_mlp" \
  -e MODEL_ALIAS="champion" \
  -e PREDICTION_THRESHOLD="0.70" \
  credit-scoring-api:local
```

La documentación interactiva quedará disponible en `http://localhost:8000/docs`.

---

## Próximos pasos (Roadmap)
- Versionado de datasets y artefactos con **DVC**.
- Integración continua (**GitHub Actions**) para ejecutar `pytest` en cada push.
