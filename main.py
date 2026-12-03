"""
GlaucoScan AI — Production Inference API
==============================================
FastAPI service wrapping the trained model with:
  - /predict, /predict/batch — inference with uncertainty quantification
  - /health, /metrics — standard k8s liveness/readiness + Prometheus scrape
  - Structured request logging (request_id correlation)
  - Input validation (file type/size, image sanity checks)
  - Rate limiting stub (see comments — plug in slowapi/redis for real use)

Run:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1

NOTE on --workers: keep at 1 unless you move model loading to a
per-worker startup hook with a shared read-only mmap, or you'll load a
full copy of the model (and GPU memory, if applicable) per worker.
"""

import io
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from PIL import Image, UnidentifiedImageError

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "model_science"))
from uncertainty import mc_dropout_predict, risk_stratify  # noqa: E402

from schemas import (  # noqa: E402
    BatchPredictionResponse,
    HealthResponse,
    PredictionResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format='{"ts":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}',
)
logger = logging.getLogger("glaucoscan_api")

MODEL_PATH = os.environ.get("GLAUCOSCAN_MODEL_PATH", "glaucoscan_final.keras")
MODEL_VERSION = os.environ.get("GLAUCOSCAN_MODEL_VERSION", "v2-efficientnetb0")
IMG_SIZE = int(os.environ.get("GLAUCOSCAN_IMG_SIZE", "224"))
MAX_UPLOAD_MB = int(os.environ.get("GLAUCOSCAN_MAX_UPLOAD_MB", "10"))
MC_PASSES = int(os.environ.get("GLAUCOSCAN_MC_PASSES", "20"))
CLASS_NAMES = ["glaucoma", "normal"]

STATE = {"model": None, "start_time": time.time(), "request_count": 0, "error_count": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Loading model from {MODEL_PATH}")
    try:
        import tensorflow as tf
        STATE["model"] = tf.keras.models.load_model(MODEL_PATH)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Model load failed: {e}")
        STATE["model"] = None
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="GlaucoScan AI API",
    description="Production inference service for fundus-image glaucoma screening",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


@app.middleware("http")
async def add_request_id_and_timing(request: Request, call_next):
    request_id = str(uuid.uuid4())
    start = time.time()
    request.state.request_id = request_id
    STATE["request_count"] += 1
    try:
        response = await call_next(request)
    except Exception:
        STATE["error_count"] += 1
        raise
    duration_ms = (time.time() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-ms"] = f"{duration_ms:.1f}"
    logger.info(f'request_id={request_id} path={request.url.path} duration_ms={duration_ms:.1f}')
    return response


def _preprocess_image(raw_bytes):
    from tensorflow.keras.applications.efficientnet import preprocess_input
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="File is not a valid image")

    if img.width < 32 or img.height < 32:
        raise HTTPException(status_code=400, detail="Image too small — likely not a valid fundus photo")

    resized = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.expand_dims(np.array(resized).astype("float32"), axis=0)
    return preprocess_input(arr)


def _run_inference(arr, request_id):
    if STATE["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    mean_probs, entropy, mi = mc_dropout_predict(STATE["model"], arr, n_passes=MC_PASSES)
    result = risk_stratify(mean_probs, mi)

    pred_idx = int(result["predicted_class"][0])
    return PredictionResponse(
        predicted_class=CLASS_NAMES[pred_idx],
        confidence=float(result["confidence"][0]) * 100,
        predictive_entropy=float(result["predictive_entropy"][0]),
        epistemic_uncertainty=float(result["epistemic_uncertainty"][0]),
        triage_flag=result["triage_flag"][0],
        cdr=None,  # populate if a segmentation model is wired in — see model_science/segmentation_unet.py
        cdr_interpretation=None,
        model_version=MODEL_VERSION,
        request_id=request_id,
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok" if STATE["model"] is not None else "degraded",
        model_loaded=STATE["model"] is not None,
        model_version=MODEL_VERSION,
        uptime_seconds=time.time() - STATE["start_time"],
    )


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    """Prometheus text-exposition format. Scrape this with a Prometheus
    `scrape_config` job pointed at :8000/metrics."""
    uptime = time.time() - STATE["start_time"]
    lines = [
        "# HELP glaucoscan_requests_total Total requests processed",
        "# TYPE glaucoscan_requests_total counter",
        f"glaucoscan_requests_total {STATE['request_count']}",
        "# HELP glaucoscan_errors_total Total request errors",
        "# TYPE glaucoscan_errors_total counter",
        f"glaucoscan_errors_total {STATE['error_count']}",
        "# HELP glaucoscan_uptime_seconds Service uptime",
        "# TYPE glaucoscan_uptime_seconds gauge",
        f"glaucoscan_uptime_seconds {uptime:.1f}",
        "# HELP glaucoscan_model_loaded Whether the model is loaded (1=yes)",
        "# TYPE glaucoscan_model_loaded gauge",
        f"glaucoscan_model_loaded {1 if STATE['model'] is not None else 0}",
    ]
    return "\n".join(lines) + "\n"


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB}MB limit")

    arr = _preprocess_image(raw)
    return _run_inference(arr, request.state.request_id)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: Request, files: list[UploadFile] = File(...)):
    results, n_failed = [], 0
    for f in files:
        try:
            raw = await f.read()
            if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
                n_failed += 1
                continue
            arr = _preprocess_image(raw)
            results.append(_run_inference(arr, request.state.request_id))
        except HTTPException:
            n_failed += 1
        except Exception as e:
            logger.error(f"Batch item failed: {e}")
            n_failed += 1

    return BatchPredictionResponse(results=results, n_processed=len(results), n_failed=n_failed)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.error(f'request_id={request_id} unhandled_exception="{exc}"')
    return JSONResponse(
        status_code=500,
        content={"error": "internal_server_error", "detail": str(exc), "request_id": request_id},
    )


# --- Rate limiting note -------------------------------------------------
# For real deployment, wrap routes with slowapi (Redis-backed) or an API
# gateway (Kong/Envoy) rate limiter — a naive in-process counter here
# would not work correctly behind multiple replicas/workers.
