"""Evaluation: pixel-level metrics between a predicted mask and the expert mask."""

import numpy as np


def confusion(pred, gt):
    """Count true positive, false positive, false negative and true negative pixels."""
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    tn = int((~pred & ~gt).sum())
    return tp, fp, fn, tn


def metrics(pred, gt):
    """Accuracy, precision, recall and F1-score for one image (Dice is also returned for reference;
    for binary masks it equals the F1-score)."""
    tp, fp, fn, tn = confusion(pred, gt)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "dice": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0,
    }


def summarise(rows):
    """Mean and standard deviation of each metric over a list of per-image results."""
    keys = rows[0].keys()
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = (float(v.mean()), float(v.std()))
    return out
