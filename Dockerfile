FROM python:3.11-slim

WORKDIR /app

# ── Dépendances système ───────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ git curl netcat-openbsd \
    && rm -rf /var/lib/apt/lists/*

# ── Dépendances Python (couche cachée — ne rebuilt que si requirements change) ─
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Code source ───────────────────────────────────────────────
COPY . .

# ── Répertoires de données attendus ──────────────────────────
RUN mkdir -p outputs/metrics outputs/models outputs/rlhf outputs/logs \
             data/production logs

# ── Variables d'environnement par défaut ─────────────────────
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    KAFKA_BOOTSTRAP_SERVERS=kafka:9092 \
    KAFKA_TOPIC_TRANSACTIONS=fraud.transactions \
    RUNNING_IN_DOCKER=true

EXPOSE 8000 7860 7861

# ── Healthcheck FastAPI (curl installé ci-dessus) ────────────
HEALTHCHECK --interval=20s --timeout=5s --start-period=45s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "main_production_final.py", "--config", "configs/config_prod.yaml"]
