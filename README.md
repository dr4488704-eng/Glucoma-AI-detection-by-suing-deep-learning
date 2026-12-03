# GlaucoScan AI — Research-Grade + Production System

Third iteration of this project. Builds on `GlaucoScan-AI-Advanced`
(EfficientNetB0 transfer learning) by adding everything needed to treat
this as a real system rather than a training script: model science
depth, a deployable API, MLOps/CI-CD, and clinical validation rigor.

## Structure

```
model_science/
  ensemble.py            Multi-backbone ensemble (avg + stacking meta-learner)
  uncertainty.py          MC Dropout epistemic uncertainty + triage flagging
  segmentation_unet.py    U-Net optic disc/cup segmentation -> CDR biomarker

api/
  main.py                 FastAPI inference service (predict, batch, health, metrics)
  schemas.py               Pydantic request/response models

deployment/
  Dockerfile               Multi-stage, non-root, healthchecked production image
  docker-compose.yml       API + Prometheus + Grafana local stack
  prometheus.yml           Scrape config
  requirements_api.txt      Lean runtime deps (no training/eval libs)

monitoring/
  drift_monitor.py         PSI-based prediction/input drift detection

clinical/
  bias_fairness.py         Subgroup (source-dataset) fairness metrics
  bootstrap_ci.py           Bootstrap confidence intervals for AUC/accuracy/F1
  dicom_support.py          DICOM read + PHI-tag anonymization

tests/
  test_suite.py             pytest suite (10 logic tests + 4 API tests)

.github/workflows/ci.yml   Lint -> test -> build&push image -> model quality gate
```

## What's genuinely new here vs. "more files"

1. **Ensembling that's actually justified**: three architecturally
   different backbones (EfficientNetB0/ResNet50V2/DenseNet121), not three
   copies of the same model — different inductive biases mean less
   correlated errors, which is where an ensemble gain actually comes from.

2. **Uncertainty quantification separated from confidence.** A softmax
   score alone can't tell you "the model hasn't seen enough cases like
   this" vs. "the model is genuinely sure." MC Dropout's epistemic
   component (`model_science/uncertainty.py`) is what should gate an
   automatic specialist-referral flag — this is the difference between a
   toy demo and something you could responsibly deploy.

3. **CDR segmentation, not just a binary label.** Ophthalmology doesn't
   reason in "glaucoma/normal" — it reasons in Cup-to-Disc Ratio against
   a known threshold (0.6-0.65). `segmentation_unet.py` uses the
   DRISHTI-GS `*SoftMap` ground-truth masks (present in the dataset from
   the start, unused by every prior version of this project) to produce
   that actual clinical measurement.

4. **Bootstrap CIs, not a bare accuracy number.** "97% accuracy" on a
   few hundred test images could have a 95% CI spanning ±5 points or
   more. `clinical/bootstrap_ci.py` is what turns a single-number claim
   into something a reviewer would actually accept.

5. **Fairness eval with an explicit limitation stated.** Subgroup =
   source dataset (proxy for population/equipment), NOT demographic
   data — the module says so directly rather than implying more than it
   can support. Equal-opportunity gap (recall disparity) is flagged as
   the metric that matters most, because a recall gap means real missed
   diagnoses in whichever subgroup is underserved.

6. **Production concerns that are usually skipped**: non-root Docker
   user, model mounted (not baked into the image), Prometheus metrics
   with correct HELP/TYPE lines, request-ID correlation through
   structured logs, a model-quality CI gate that's separate from code
   tests (a green test suite says nothing about whether a newly trained
   model regressed).

## What's still NOT done (explicitly, so scope is honest)

- No real trained model artifacts ship in this repo — you run
  `training/` from `GlaucoScan-AI-Advanced` (or retrain a per-backbone
  ensemble member) to produce them.
- The DICOM anonymizer strips standard PHI tags but does **not** handle
  burned-in pixel annotations — flagged explicitly in
  `dicom_support.py`, not silently ignored.
- No authentication/authorization on the API — add an API gateway or
  FastAPI dependency-injected auth before any non-local deployment.
- No real rate limiting (noted as a stub in `api/main.py`) — a
  single-process in-memory counter doesn't work correctly behind
  multiple replicas.
- No IRB/regulatory pathway (FDA SaMD, CE marking, etc.) — this remains
  a research/engineering artifact, not a cleared medical device, and
  every app-level disclaimer from earlier versions still applies.

## Running it

```bash
pip install -r requirements_advanced.txt

# Tests that don't need a trained model or TensorFlow installed:
pytest tests/test_suite.py -v -k "BootstrapCI or DriftMonitor or Fairness or SegmentationCDR"

# Full API locally (needs a model at ./models/glaucoscan_final.keras):
export GLAUCOSCAN_MODEL_PATH=./models/glaucoscan_final.keras
uvicorn api.main:app --reload

# Full stack with monitoring:
docker compose -f deployment/docker-compose.yml up --build
# API:        http://localhost:8000/docs
# Prometheus: http://localhost:9090
# Grafana:    http://localhost:3000 (admin/changeme — change this)
```

## Verified in this environment

All 10 Python files compile cleanly (`py_compile`). The 10 pure-logic
tests (bootstrap CI, drift PSI, fairness gaps, CDR computation) pass
against this sandbox's Python/scikit-learn — no TensorFlow or trained
model required for those. The FastAPI/TensorFlow-dependent tests and
Docker build were not executed here (no GPU/TF runtime in this sandbox)
and should be run in your own environment before relying on them.
