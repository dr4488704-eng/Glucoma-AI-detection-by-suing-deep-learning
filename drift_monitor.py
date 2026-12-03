"""
GlaucoScan AI — Drift Monitoring
======================================
Detects two kinds of drift in production:

1. Prediction drift: has the distribution of model outputs shifted from
   what it was on the validation set? (e.g. suddenly predicting
   "glaucoma" on 60% of images when validation baseline was 20% — sign
   of an upstream data problem: new camera, different patient
   population, corrupted uploads, etc.)

2. Input drift: has the distribution of raw pixel statistics (brightness,
   contrast) shifted? Fundus cameras/settings vary by clinic — if a new
   deployment site's images look statistically different from training
   data, the model's calibration guarantees no longer hold.

Uses Population Stability Index (PSI), a standard drift metric:
  PSI < 0.1  -> no significant shift
  0.1 - 0.25 -> moderate shift, investigate
  > 0.25     -> significant shift, model may need retraining/recalibration

This is meant to run as a scheduled job (cron/Airflow) against a rolling
window of production logs, not inline with every request.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


def population_stability_index(expected, actual, n_bins=10):
    """PSI between two 1D distributions using quantile bins from the
    'expected' (baseline/reference) distribution."""
    expected = np.asarray(expected)
    actual = np.asarray(actual)

    breakpoints = np.quantile(expected, np.linspace(0, 1, n_bins + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    breakpoints = np.unique(breakpoints)

    expected_pct = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_pct = np.histogram(actual, bins=breakpoints)[0] / len(actual)

    eps = 1e-6
    expected_pct = np.clip(expected_pct, eps, None)
    actual_pct = np.clip(actual_pct, eps, None)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def interpret_psi(psi):
    if psi < 0.1:
        return "STABLE"
    elif psi < 0.25:
        return "MODERATE_DRIFT — investigate"
    return "SIGNIFICANT_DRIFT — recommend retraining/recalibration review"


@dataclass
class DriftReport:
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    prediction_psi: float = 0.0
    prediction_drift_status: str = ""
    confidence_psi: float = 0.0
    confidence_drift_status: str = ""
    brightness_psi: float = 0.0
    brightness_drift_status: str = ""
    n_baseline_samples: int = 0
    n_production_samples: int = 0

    def to_dict(self):
        return self.__dict__

    def any_significant_drift(self):
        return "SIGNIFICANT" in (
            self.prediction_drift_status
            + self.confidence_drift_status
            + self.brightness_drift_status
        )


def compute_drift_report(baseline_log, production_log):
    """baseline_log / production_log: list of dicts, each with keys
    'glaucoma_prob' (float, the glaucoma-class softmax output) and
    'mean_brightness' (float, mean pixel intensity of the input image —
    log this at inference time in the API for real use)."""
    baseline_probs = [r["glaucoma_prob"] for r in baseline_log]
    prod_probs = [r["glaucoma_prob"] for r in production_log]

    baseline_conf = [max(r["glaucoma_prob"], 1 - r["glaucoma_prob"]) for r in baseline_log]
    prod_conf = [max(r["glaucoma_prob"], 1 - r["glaucoma_prob"]) for r in production_log]

    baseline_brightness = [r.get("mean_brightness", 0) for r in baseline_log]
    prod_brightness = [r.get("mean_brightness", 0) for r in production_log]

    pred_psi = population_stability_index(baseline_probs, prod_probs)
    conf_psi = population_stability_index(baseline_conf, prod_conf)
    bright_psi = population_stability_index(baseline_brightness, prod_brightness)

    return DriftReport(
        prediction_psi=pred_psi,
        prediction_drift_status=interpret_psi(pred_psi),
        confidence_psi=conf_psi,
        confidence_drift_status=interpret_psi(conf_psi),
        brightness_psi=bright_psi,
        brightness_drift_status=interpret_psi(bright_psi),
        n_baseline_samples=len(baseline_log),
        n_production_samples=len(production_log),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--baseline_log", required=True, help="JSON lines file, validation-set logged predictions")
    p.add_argument("--production_log", required=True, help="JSON lines file, recent production predictions")
    p.add_argument("--output", default="./drift_report.json")
    args = p.parse_args()

    def load_jsonl(path):
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]

    baseline = load_jsonl(args.baseline_log)
    production = load_jsonl(args.production_log)
    report = compute_drift_report(baseline, production)

    with open(args.output, "w") as f:
        json.dump(report.to_dict(), f, indent=2)

    print(json.dumps(report.to_dict(), indent=2))
    if report.any_significant_drift():
        print("\n⚠️  SIGNIFICANT DRIFT DETECTED — see status fields above.")
