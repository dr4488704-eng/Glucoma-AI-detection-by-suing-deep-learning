# GlaucoScan AI — Production API image
# Multi-stage build: keeps the final image free of build tools/caches.

FROM python:3.11-slim AS builder

WORKDIR /build
COPY deployment/requirements_api.txt .
RUN pip install --no-cache-dir --user -r requirements_api.txt

FROM python:3.11-slim

# Non-root user — never run inference services as root in production.
RUN groupadd -r glaucoscan && useradd -r -g glaucoscan glaucoscan

WORKDIR /app
COPY --from=builder /root/.local /home/glaucoscan/.local
COPY api/ ./api/
COPY model_science/uncertainty.py ./model_science/uncertainty.py

ENV PATH=/home/glaucoscan/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    GLAUCOSCAN_MODEL_PATH=/models/glaucoscan_final.keras \
    GLAUCOSCAN_MODEL_VERSION=v2-efficientnetb0

# Model is mounted at runtime (see docker-compose.yml), not baked into
# the image — keeps the image small and lets you swap model versions
# without rebuilding.
RUN mkdir -p /models && chown -R glaucoscan:glaucoscan /app /models

USER glaucoscan

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
