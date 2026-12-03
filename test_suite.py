"""
Basic test suite for the GlaucoScan AI API and core utility modules.
Run with: pytest tests/ -v

Note: tests that require a real trained model (predict/batch) are
skipped if GLAUCOSCAN_MODEL_PATH isn't set — this lets the health/schema
tests run in CI without needing model artifacts checked into the repo.
"""

import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "api"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "model_science"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "clinical"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "monitoring"))

MODEL_AVAILABLE = os.path.exists(os.environ.get("GLAUCOSCAN_MODEL_PATH", ""))


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from main import app
    return TestClient(app)


def test_health_endpoint_responds(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert "status" in body
    assert "model_loaded" in body


def test_metrics_endpoint_is_prometheus_format(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "glaucoscan_requests_total" in resp.text
    assert "# HELP" in resp.text


def test_predict_rejects_non_image_file(client):
    resp = client.post(
        "/predict",
        files={"file": ("test.txt", b"not an image", "text/plain")},
    )
    assert resp.status_code == 400


def test_predict_rejects_oversized_file(client, monkeypatch):
    monkeypatch.setenv("GLAUCOSCAN_MAX_UPLOAD_MB", "1")
    big_payload = b"0" * (2 * 1024 * 1024)
    resp = client.post(
        "/predict",
        files={"file": ("big.png", big_payload, "image/png")},
    )
    assert resp.status_code in (400, 413)


class TestBootstrapCI:
    def test_bootstrap_ci_contains_point_estimate(self):
        from bootstrap_ci import bootstrap_metric_ci
        from sklearn.metrics import accuracy_score

        y_true = np.array([0, 1] * 50)
        y_pred = np.array([0, 1] * 45 + [1, 0] * 5)

        point, lo, hi, _ = bootstrap_metric_ci(y_true, y_pred, accuracy_score, n_bootstrap=200)
        assert lo <= point <= hi

    def test_full_metric_report_has_expected_keys(self):
        from bootstrap_ci import full_metric_report

        rng = np.random.RandomState(0)
        y_true = rng.randint(0, 2, 100)
        y_pred_prob = np.clip(y_true + rng.normal(0, 0.3, 100), 0, 1)
        y_pred_label = (y_pred_prob > 0.5).astype(int)

        report = full_metric_report(y_true, y_pred_label, y_pred_prob, n_bootstrap=200)
        assert "accuracy" in report
        assert "roc_auc" in report
        assert report["n_samples"] == 100


class TestDriftMonitor:
    def test_psi_is_near_zero_for_identical_distributions(self):
        from drift_monitor import population_stability_index

        rng = np.random.RandomState(0)
        dist = rng.normal(0.5, 0.1, 1000)
        psi = population_stability_index(dist, dist)
        assert psi < 0.01

    def test_psi_is_large_for_shifted_distributions(self):
        from drift_monitor import population_stability_index

        rng = np.random.RandomState(0)
        baseline = rng.normal(0.3, 0.05, 1000)
        shifted = rng.normal(0.8, 0.05, 1000)
        psi = population_stability_index(baseline, shifted)
        assert psi > 0.25

    def test_interpret_psi_thresholds(self):
        from drift_monitor import interpret_psi

        assert interpret_psi(0.05) == "STABLE"
        assert "MODERATE" in interpret_psi(0.15)
        assert "SIGNIFICANT" in interpret_psi(0.30)


class TestFairness:
    def test_subgroup_metrics_computed_per_group(self):
        from bias_fairness import compute_subgroup_metrics

        y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0])
        y_pred = np.array([1, 0, 1, 1, 1, 0, 0, 0])
        groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])

        result = compute_subgroup_metrics(y_true, y_pred, groups)
        assert "A" in result and "B" in result
        assert result["A"]["n_samples"] == 4

    def test_fairness_gap_flags_high_disparity(self):
        from bias_fairness import fairness_gaps

        subgroup_metrics = {
            "A": {"recall_sensitivity": 0.95, "precision_ppv": 0.90},
            "B": {"recall_sensitivity": 0.60, "precision_ppv": 0.85},
        }
        gaps = fairness_gaps(subgroup_metrics)
        assert gaps["equal_opportunity_gap"] == pytest.approx(0.35)
        assert "HIGH" in gaps["equal_opportunity_gap_interpretation"]


class TestSegmentationCDR:
    def test_cdr_computation_area_method(self):
        from segmentation_unet import compute_cdr

        disc_mask = np.zeros((100, 100))
        disc_mask[20:80, 20:80] = 1  # 60x60 disc
        cup_mask = np.zeros((100, 100))
        cup_mask[40:60, 40:60] = 1  # 20x20 cup

        cdr = compute_cdr(disc_mask, cup_mask, method="area")
        expected = np.sqrt((20 * 20) / (60 * 60))
        assert cdr == pytest.approx(expected, rel=1e-3)

    def test_cdr_none_when_no_disc_detected(self):
        from segmentation_unet import compute_cdr

        disc_mask = np.zeros((100, 100))
        cup_mask = np.zeros((100, 100))
        assert compute_cdr(disc_mask, cup_mask) is None

    def test_interpret_cdr_flags_referral_threshold(self):
        from segmentation_unet import interpret_cdr

        assert "referral" in interpret_cdr(0.75).lower()
        assert "normal" in interpret_cdr(0.3).lower()
        assert "failed" in interpret_cdr(None).lower()
