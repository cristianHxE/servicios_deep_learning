# ============================================================
# ETAPA 1: BUILDER (instala dependencias)
# ============================================================
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY python/credit_scoring/requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 && \
    pip install --no-cache-dir -r requirements.txt

# ============================================================
# ETAPA 2: RUNTIME (imagen final limpia y ligera)
# ============================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HOME=/home/appuser

WORKDIR /app

# Usuario sin privilegios de root (buena práctica de seguridad)
RUN addgroup --system appgroup && \
    adduser --system --ingroup appgroup --home /home/appuser appuser

# Copiamos solo las librerías ya instaladas desde builder
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copiamos únicamente el código fuente necesario para inferencia/API
COPY --chown=appuser:appgroup python/credit_scoring/src ./src

USER appuser

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn src.server.app:app --host 0.0.0.0 --port ${PORT:-8080}"]
