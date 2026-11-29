"""Panoramic semantic segmentation metrics.

Pixel confusion matrices are summed over all evaluated panoramas, and the
per-class IoU is averaged over the classes. GT pixels without a label
(Stanford-2D-3D-S "missing" and <UNK>) count as false positives for any class
predicted on them. Pixels without a prediction, because they have no depth,
count as false negatives.
"""
import numpy as np


def pixel_confusion(pred, gt, num_classes):
    """(C + 1, C + 1) counts; row C is unlabeled GT, column C is a missing prediction."""
    g = np.where(gt < num_classes, gt, num_classes).astype(np.int64).ravel()
    p = np.where(pred < num_classes, pred, num_classes).astype(np.int64).ravel()
    return np.bincount(g * (num_classes + 1) + p, minlength=(num_classes + 1) ** 2).reshape(
        num_classes + 1, num_classes + 1)


def iou(confusion):
    """Per-class IoU from a pooled pixel confusion matrix; NaN where a class is absent."""
    C = confusion.shape[0] - 1
    tp = np.diag(confusion)[:C].astype(float)
    fp = confusion[:, :C].sum(axis=0) - tp
    fn = confusion[:C, :].sum(axis=1) - tp
    denom = tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, tp / denom, np.nan)
