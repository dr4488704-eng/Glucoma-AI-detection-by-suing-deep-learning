"""
GlaucoScan AI — Bias / Fairness Evaluation
================================================
The combined training set draws from three source datasets — ACRIMA
(Spain), DRISHTI-GS (India), RIM-ONE (Spain) — collected on different
camera equipment, in different populations. A model that performs well
"on average" can still perform very differently per subgroup, and a
subgroup here is a reasonable proxy for population/equipment differences
since we don't have demographic labels for these particular datasets.

This script computes standard fairness metrics PER SOURCE DATASET
(and, if you have demographic metadata for your own deployment data,
the same functions apply directly to e.g. age band or sex once you have
a column for it):

  - Equalized performance: accuracy/recall/precision per subgroup
  - Equal opportunity difference: |TPR_group_A - TPR_group_B|
    (the standard "are we catching disease equally well across groups"
    fairness metric — this is usually the one that matters most
    clinically, since a lower recall in one subgroup means real missed
    diagnoses in that subgroup)
  - Predictive parity: |PPV_group_A - PPV_group_B|

IMPORTANT: source-dataset origin is a proxy, not a demographic label.
Do not present "performs equally across ACRIMA/DRISHTI-GS/RIM-ONE" as
"performs equally across demographic groups" — that requires actual
demographic metadata, which these public datasets mostly don't provide.
State this limitation explicitly in any real report.
"""

import json
import os

import numpy as np
from sklearn.metrics import confusion_matrix


def compute_subgroup_metrics(y_true, y_pred, groups, group_names=None):
    """y_true, y_pred: 1D arrays of 0/1 (1 = glaucoma, positive class)
    groups: 1D array of subgroup labels (e.g. source dataset name)
    """
    if group_names is None:
        group_names = sorted(set(groups))

    results = {}
    for g in group_names:
        mask = groups == g
        n = int(mask.sum())
        if n == 0:
            continue
        yt, yp = y_true[mask], y_pred[mask]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()

        recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")       # sensitivity / TPR
        specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")  # TNR
        precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")    # PPV
        accuracy = (tp + tn) / n

        results[g] = {
            "n_samples": n,
            "accuracy": accuracy,
            "recall_sensitivity": recall,
            "specificity": specificity,
            "precision_ppv": precision,
            "n_positive": int((yt == 1).sum()),
            "n_negative": int((yt == 0).sum()),
        }
    return results


def fairness_gaps(subgroup_metrics):
    """Computes pairwise max gaps across all subgroups for the metrics
    that matter most for clinical fairness: recall (missed-diagnosis
    risk) and precision (false-alarm risk)."""
    groups = list(subgroup_metrics.keys())
    if len(groups) < 2:
        return {"warning": "Need >=2 subgroups to compute fairness gaps"}

    recalls = {g: m["recall_sensitivity"] for g, m in subgroup_metrics.items()}
    precisions = {g: m["precision_ppv"] for g, m in subgroup_metrics.items()}

    valid_recalls = {g: v for g, v in recalls.items() if not np.isnan(v)}
    valid_precisions = {g: v for g, v in precisions.items() if not np.isnan(v)}

    eq_opp_gap = (max(valid_recalls.values()) - min(valid_recalls.values())
                  if valid_recalls else float("nan"))
    pred_parity_gap = (max(valid_precisions.values()) - min(valid_precisions.values())
                        if valid_precisions else float("nan"))

    return {
        "equal_opportunity_gap": eq_opp_gap,
        "equal_opportunity_gap_interpretation": _interpret_gap(eq_opp_gap, "recall/sensitivity"),
        "predictive_parity_gap": pred_parity_gap,
        "predictive_parity_gap_interpretation": _interpret_gap(pred_parity_gap, "precision"),
        "worst_recall_group": min(valid_recalls, key=valid_recalls.get) if valid_recalls else None,
        "worst_precision_group": min(valid_precisions, key=valid_precisions.get) if valid_precisions else None,
    }


def _interpret_gap(gap, metric_name):
    if np.isnan(gap):
        return "insufficient data"
    if gap < 0.05:
        return f"Low disparity in {metric_name} across subgroups (<5pp gap)"
    elif gap < 0.15:
        return f"Moderate disparity in {metric_name} ({gap*100:.1f}pp gap) — worth investigating"
    return f"HIGH disparity in {metric_name} ({gap*100:.1f}pp gap) — do not deploy without addressing this"


def full_fairness_report(y_true, y_pred, groups, output_path=None):
    subgroup_metrics = compute_subgroup_metrics(np.array(y_true), np.array(y_pred), np.array(groups))
    gaps = fairness_gaps(subgroup_metrics)

    report = {
        "subgroup_metrics": subgroup_metrics,
        "fairness_gaps": gaps,
        "limitation_note": (
            "Subgroups here are SOURCE DATASET (ACRIMA/DRISHTI-GS/RIM-ONE), "
            "used as a proxy for population/equipment differences. This is "
            "NOT a substitute for evaluation against actual demographic "
            "metadata (age, sex, ethnicity) where available."
        ),
    }
    if output_path:
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
    return report


if __name__ == "__main__":
    import argparse

    import pandas as pd

    p = argparse.ArgumentParser(description="Run subgroup fairness evaluation")
    p.add_argument("--predictions_csv", required=True,
                    help="CSV with columns: y_true, y_pred, subgroup")
    p.add_argument("--output", default="./fairness_report.json")
    args = p.parse_args()

    df = pd.read_csv(args.predictions_csv)
    report = full_fairness_report(df["y_true"], df["y_pred"], df["subgroup"], args.output)
    print(json.dumps(report, indent=2, default=str))
