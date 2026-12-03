"""
GlaucoScan AI — Uncertainty Quantification
================================================
Monte Carlo Dropout: run T stochastic forward passes (dropout active at
inference time, unlike normal inference) and use the variance across
passes as an uncertainty estimate, alongside predictive entropy.

Why this matters clinically: a plain softmax confidence score conflates
two different things — "the model is sure" and "the model has seen
enough similar cases to be sure." MC Dropout separates epistemic
uncertainty (model doesn't know) from a single point estimate, which is
exactly the signal you want to gate an automatic "refer to specialist"
flag on. A high-confidence-but-high-variance prediction should NOT be
treated the same as a high-confidence-low-variance one.

Usage:
    from uncertainty import mc_dropout_predict
    mean_probs, uncertainty = mc_dropout_predict(model, image_batch, n_passes=30)
"""

import numpy as np
import tensorflow as tf


def enable_mc_dropout(model):
    """Forces Dropout layers to stay active during inference by wrapping
    calls with training=True. Returns a function, not a mutated model —
    Keras models don't have a clean global inference-mode toggle."""
    def predict_with_dropout(x):
        return model(x, training=True)
    return predict_with_dropout


def mc_dropout_predict(model, x_batch, n_passes=30):
    """Runs n_passes stochastic forward passes and returns:
      - mean_probs: (N, n_classes) averaged prediction
      - predictive_entropy: (N,) entropy of the mean prediction (total uncertainty)
      - mutual_info: (N,) approx. epistemic uncertainty (BALD-style),
        i.e. predictive_entropy minus the average per-pass entropy
    """
    predict_fn = enable_mc_dropout(model)
    all_probs = np.stack(
        [predict_fn(x_batch).numpy() for _ in range(n_passes)], axis=0
    )  # (T, N, n_classes)

    mean_probs = all_probs.mean(axis=0)
    eps = 1e-9

    predictive_entropy = -np.sum(mean_probs * np.log(mean_probs + eps), axis=1)

    per_pass_entropy = -np.sum(all_probs * np.log(all_probs + eps), axis=2)  # (T, N)
    expected_entropy = per_pass_entropy.mean(axis=0)

    mutual_info = predictive_entropy - expected_entropy  # epistemic component
    return mean_probs, predictive_entropy, mutual_info


def risk_stratify(mean_probs, mutual_info, entropy_thresh=0.3, mi_thresh=0.15):
    """Combines prediction + epistemic uncertainty into an actionable
    triage flag. Thresholds are placeholders — in a real deployment these
    must be calibrated against a labeled validation set where you know
    the actual error rate at each uncertainty level (see clinical/
    bootstrap_ci.py for how to estimate that properly), not hand-picked."""
    pred_class = np.argmax(mean_probs, axis=1)
    confidence = np.max(mean_probs, axis=1)
    entropy = -np.sum(mean_probs * np.log(mean_probs + 1e-9), axis=1)

    flags = []
    for i in range(len(pred_class)):
        if mutual_info[i] > mi_thresh:
            flags.append("HIGH_EPISTEMIC_UNCERTAINTY — refer to specialist, do not trust model output")
        elif entropy[i] > entropy_thresh:
            flags.append("AMBIGUOUS — borderline case, recommend manual review")
        else:
            flags.append("CONFIDENT")
    return {
        "predicted_class": pred_class,
        "confidence": confidence,
        "predictive_entropy": entropy,
        "epistemic_uncertainty": mutual_info,
        "triage_flag": flags,
    }


if __name__ == "__main__":
    import argparse
    from PIL import Image

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--image_path", required=True)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--n_passes", type=int, default=30)
    args = p.parse_args()

    model = tf.keras.models.load_model(args.model_path)
    img = Image.open(args.image_path).convert("RGB").resize((args.img_size, args.img_size))
    x = np.expand_dims(np.array(img).astype("float32"), axis=0)

    mean_probs, entropy, mi = mc_dropout_predict(model, x, n_passes=args.n_passes)
    result = risk_stratify(mean_probs, mi)
    serializable = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in result.items()}
    print(serializable)
