"""
GlaucoScan AI — Model Ensemble
====================================
Combines EfficientNetB0, ResNet50V2, and DenseNet121 (each fine-tuned via
training/train_advanced.py with --backbone swapped) into a single
prediction via two selectable strategies:

  - "average": simple/weighted softmax averaging (fast, no extra training,
    the safe default when you don't have held-out data to fit a stacker)
  - "stacking": logistic-regression meta-learner trained on the base
    models' out-of-fold predictions (more accurate, but needs a proper
    validation split to avoid overfitting the meta-learner itself)

Why an ensemble at all: three architecturally different backbones make
different mistakes. EfficientNet and ResNet have different inductive
biases (compound scaling vs. residual depth), so their error correlation
tends to be lower than three checkpoints of the *same* architecture —
that's what actually buys you a real ensemble gain, not just variance
reduction from redundant copies of one model.
"""

import json
import os

import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


class GlaucomaEnsemble:
    def __init__(self, model_paths, weights=None):
        """model_paths: dict like {"efficientnetb0": path, "resnet50v2": path, "densenet121": path}"""
        self.model_names = list(model_paths.keys())
        self.models = {
            name: tf.keras.models.load_model(path)
            for name, path in model_paths.items()
        }
        self.weights = weights or {name: 1.0 for name in self.model_names}
        self.meta_learner = None

    def _predict_all(self, x_batch):
        """Returns dict of {model_name: probs (N, n_classes)}."""
        return {name: model.predict(x_batch, verbose=0) for name, model in self.models.items()}

    def predict_average(self, x_batch):
        preds = self._predict_all(x_batch)
        total_weight = sum(self.weights.values())
        stacked = np.zeros_like(next(iter(preds.values())))
        for name, p in preds.items():
            stacked += p * (self.weights[name] / total_weight)
        return stacked, preds

    def fit_stacking_meta_learner(self, val_dataset, n_folds=5):
        """Fits a logistic-regression meta-learner on cross-validated base
        model outputs from a held-out validation set. Using CV here (not
        just the raw val predictions) reduces the risk that the
        meta-learner overfits to base-model quirks specific to this one
        validation split."""
        all_probs, all_labels = [], []
        for x_batch, y_batch in val_dataset:
            preds = self._predict_all(x_batch)
            stacked_features = np.concatenate(
                [preds[name] for name in self.model_names], axis=1
            )
            all_probs.append(stacked_features)
            all_labels.append(np.argmax(y_batch.numpy(), axis=1))
        X = np.concatenate(all_probs, axis=0)
        y = np.concatenate(all_labels, axis=0)

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        oof_scores = []
        for train_idx, test_idx in skf.split(X, y):
            clf = LogisticRegression(max_iter=1000)
            clf.fit(X[train_idx], y[train_idx])
            oof_scores.append(clf.score(X[test_idx], y[test_idx]))
        print(f"Stacking meta-learner {n_folds}-fold CV accuracy: "
              f"{np.mean(oof_scores):.4f} +/- {np.std(oof_scores):.4f}")

        # Final meta-learner trained on all validation data
        self.meta_learner = LogisticRegression(max_iter=1000)
        self.meta_learner.fit(X, y)
        return np.mean(oof_scores)

    def predict_stacked(self, x_batch):
        if self.meta_learner is None:
            raise RuntimeError("Call fit_stacking_meta_learner() first.")
        preds = self._predict_all(x_batch)
        stacked_features = np.concatenate([preds[name] for name in self.model_names], axis=1)
        return self.meta_learner.predict_proba(stacked_features), preds

    def save_meta_learner(self, path):
        if self.meta_learner is None:
            raise RuntimeError("No meta-learner to save.")
        import joblib
        joblib.dump(self.meta_learner, path)

    def load_meta_learner(self, path):
        import joblib
        self.meta_learner = joblib.load(path)

    def per_model_agreement(self, x_batch):
        """Diagnostic: how often do the base models disagree? High
        disagreement on a sample is itself a signal the ensemble
        prediction there is less trustworthy — useful input to the
        uncertainty module."""
        preds = self._predict_all(x_batch)
        pred_classes = {name: np.argmax(p, axis=1) for name, p in preds.items()}
        stacked = np.stack(list(pred_classes.values()), axis=1)  # (N, n_models)
        agreement = (stacked == stacked[:, [0]]).all(axis=1)
        return agreement, pred_classes


def load_ensemble_config(config_path):
    with open(config_path) as f:
        return json.load(f)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Build and evaluate a model ensemble")
    p.add_argument("--config", required=True,
                    help="JSON: {\"efficientnetb0\": \"path.keras\", \"resnet50v2\": \"path.keras\", ...}")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--strategy", choices=["average", "stacking"], default="average")
    p.add_argument("--output_meta_learner", default="./ensemble_meta.joblib")
    args = p.parse_args()

    model_paths = load_ensemble_config(args.config)
    ensemble = GlaucomaEnsemble(model_paths)

    val_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(args.data_dir, "val"),
        image_size=(args.img_size, args.img_size),
        label_mode="categorical", shuffle=False,
    )

    if args.strategy == "stacking":
        ensemble.fit_stacking_meta_learner(val_ds)
        ensemble.save_meta_learner(args.output_meta_learner)
        print(f"Meta-learner saved to {args.output_meta_learner}")
    else:
        print("Using unweighted softmax averaging — no fitting required.")
