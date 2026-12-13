"""Unified evaluation metrics and Stratified 5-Fold CV utilities."""
import numpy as np
from sklearn.metrics import f1_score, cohen_kappa_score, log_loss
from sklearn.model_selection import StratifiedKFold

N_FOLDS = 5
RANDOM_STATE = 42


def get_cv_splits(y, n_splits: int = N_FOLDS, random_state: int = RANDOM_STATE):
    """Return deterministic Stratified K-Fold splits shared across all stages."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(skf.split(np.zeros(len(y)), y))


def evaluate_predictions(y_true, y_pred, y_proba=None) -> dict:
    """Compute Micro-F1, Macro-F1, Quadratic Weighted Kappa, per-class F1, and optional Log-Loss.

    Expects y_true and y_pred in {1, 2, 3} (or {0, 1, 2} consistently).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = sorted(np.unique(y_true))
    per_class = f1_score(y_true, y_pred, labels=labels, average=None)

    res = {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro")),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "f1_g1": float(per_class[0]),
        "f1_g2": float(per_class[1]),
        "f1_g3": float(per_class[2]),
    }
    if y_proba is not None:
        # Clip probabilities slightly for numerical stability
        proba = np.clip(np.asarray(y_proba, dtype=np.float64), 1e-15, 1.0 - 1e-15)
        proba = proba / proba.sum(axis=1, keepdims=True)
        res["log_loss"] = float(log_loss(y_true, proba, labels=labels))
    return res
