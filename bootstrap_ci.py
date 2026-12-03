"""
GlaucoScan AI — Bootstrap Confidence Intervals
====================================================
A single reported "AUC = 0.94" from one test split is a point estimate,
not evidence of precision. With a few hundred test images (typical for
this combined dataset), the true AUC could plausibly be anywhere in a
surprisingly wide band. Bootstrap resampling gives you that band without
requiring a distributional assumption AUC/F1/etc. don't cleanly satisfy.

This is the piece that turns "97% accuracy" (unqualified, as originally
reported) into "97% accuracy, 95% CI [93.1%, 99.2%], n=214" — the latter
is what any clinical or regulatory reviewer will actually ask for.
"""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def bootstrap_metric_ci(y_true, y_pred_or_prob, metric_fn, n_bootstrap=2000,
                         confidence_level=0.95, seed=42):
    """Generic percentile-bootstrap CI for any sklearn-style metric
    function taking (y_true, y_pred_or_prob).

    Returns (point_estimate, ci_lower, ci_upper, bootstrap_distribution).
    """
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    y_pred_or_prob = np.asarray(y_pred_or_prob)
    n = len(y_true)

    point_estimate = metric_fn(y_true, y_pred_or_prob)

    boot_scores = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        y_true_boot = y_true[idx]
        y_pred_boot = y_pred_or_prob[idx]
        # Skip degenerate resamples (e.g. only one class present —
        # breaks AUC). Retry with a new draw rather than silently
        # biasing the distribution by dropping the iteration.
        attempts = 0
        while len(np.unique(y_true_boot)) < 2 and attempts < 10:
            idx = rng.randint(0, n, n)
            y_true_boot = y_true[idx]
            y_pred_boot = y_pred_or_prob[idx]
            attempts += 1
        boot_scores[i] = metric_fn(y_true_boot, y_pred_boot)

    alpha = 1 - confidence_level
    ci_lower = np.percentile(boot_scores, 100 * alpha / 2)
    ci_upper = np.percentile(boot_scores, 100 * (1 - alpha / 2))

    return float(point_estimate), float(ci_lower), float(ci_upper), boot_scores


def full_metric_report(y_true, y_pred_labels, y_pred_prob, n_bootstrap=2000):
    """y_true, y_pred_labels: 0/1 arrays. y_pred_prob: positive-class
    probability array (for AUC)."""
    report = {}

    acc, acc_lo, acc_hi, _ = bootstrap_metric_ci(
        y_true, y_pred_labels, accuracy_score, n_bootstrap
    )
    report["accuracy"] = {"point": acc, "ci_95_lower": acc_lo, "ci_95_upper": acc_hi}

    f1, f1_lo, f1_hi, _ = bootstrap_metric_ci(
        y_true, y_pred_labels, f1_score, n_bootstrap
    )
    report["f1"] = {"point": f1, "ci_95_lower": f1_lo, "ci_95_upper": f1_hi}

    auc, auc_lo, auc_hi, _ = bootstrap_metric_ci(
        y_true, y_pred_prob, roc_auc_score, n_bootstrap
    )
    report["roc_auc"] = {"point": auc, "ci_95_lower": auc_lo, "ci_95_upper": auc_hi}

    report["n_samples"] = int(len(y_true))
    report["n_bootstrap_iterations"] = n_bootstrap

    ci_width = auc_hi - auc_lo
    if ci_width > 0.15:
        report["sample_size_warning"] = (
            f"AUC 95% CI width is {ci_width:.3f} — quite wide. Consider "
            "this evidence of insufficient test-set size for a confident "
            "clinical performance claim, not just a footnote."
        )

    return report


if __name__ == "__main__":
    import argparse
    import json

    import pandas as pd

    p = argparse.ArgumentParser()
    p.add_argument("--predictions_csv", required=True,
                    help="CSV with columns: y_true (0/1), y_pred_label (0/1), y_pred_prob (float)")
    p.add_argument("--n_bootstrap", type=int, default=2000)
    p.add_argument("--output", default="./bootstrap_report.json")
    args = p.parse_args()

    df = pd.read_csv(args.predictions_csv)
    report = full_metric_report(
        df["y_true"].values, df["y_pred_label"].values, df["y_pred_prob"].values,
        n_bootstrap=args.n_bootstrap,
    )
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
