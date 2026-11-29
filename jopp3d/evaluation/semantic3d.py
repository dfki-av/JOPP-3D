"""3D semantic segmentation metrics on S3DIS rooms.

Ground truth comes from a room's ``Annotations/<class>_<n>.txt`` files.
Predictions are matched to annotated points by coordinates rounded to 5
decimals; where several predicted points share a coordinate, the last one wins.
Annotated points without a predicted counterpart are ignored.

Per room this gives a confusion matrix and per-class IoU and accuracy. Rooms
are combined with one of two protocols:

``individual`` (default)
    Every room is scored on its own. The metrics are the NaN-skipping mean of
    the (room x class) IoU and accuracy matrices. The five rooms captured in
    both area_5a and area_5b are left out of both areas.
``full``
    All rooms are scored together: their confusion matrices are summed, and
    the per-class IoU and accuracy are averaged over the 13 classes. Each room
    is counted once, and for rooms in both area_5a and area_5b the area_5b
    copy is used.
"""
import glob
import os
import re
import warnings

import numpy as np
import pandas as pd

from jopp3d.datasets.s3dis import CLASSES

# Rooms captured in both area_5a and area_5b of Stanford-2D-3D-S
SHARED_AREA5_ROOMS = ("hallway_1", "hallway_2", "hallway_5", "hallway_7", "lobby_1")
_ANNOTATION = re.compile(r"^[A-Za-z]+_\d+\.txt$")


def _read_xyz(path):
    return pd.read_csv(path, sep=r"\s+", header=None, usecols=[0, 1, 2],
                       float_precision="round_trip").to_numpy()


def load_room_gt(annotation_dir, classes=CLASSES, strict_names=True):
    """Coordinates (G, 3) and class indices (G,) of a room's annotated points.

    ``strict_names=False`` reads every ``*.txt`` in the folder, including the
    stray duplicate Area_5/office_36/Annotations/"wall_3 (1).txt".
    """
    coords, labels = [], []
    for path in sorted(glob.glob(os.path.join(annotation_dir, "*.txt"))):
        name = os.path.basename(path)
        if strict_names and not _ANNOTATION.match(name):
            continue
        cls = name.split("_")[0]
        if cls not in classes:
            continue
        xyz = _read_xyz(path)
        coords.append(xyz)
        labels.append(np.full(len(xyz), classes.index(cls)))
    return np.concatenate(coords), np.concatenate(labels)


def _keys(coords):
    k = np.rint(np.round(coords, 5) * 1e5).astype(np.int64)
    return pd.DataFrame(k, columns=["x", "y", "z"])


def room_statistics(gt_coords, gt_labels, pred_coords, pred_labels, num_classes=len(CLASSES)):
    """Confusion matrix and per-class accuracy of one room.

    Returns:
        confusion: (C, C + 1) int64; rows are GT classes, and the last column
            counts predictions outside the class list.
        acc_correct: (C,) distinct annotated coordinates of each class whose
            prediction is that class; ``acc_correct / gt_count`` is the
            per-class accuracy of the ``individual`` protocol.
        gt_count: (C,) annotated points per class.
    """
    pred = _keys(pred_coords)
    pred["label"] = np.where((pred_labels >= 0) & (pred_labels < num_classes), pred_labels, num_classes)
    pred = pred.drop_duplicates(subset=["x", "y", "z"], keep="last")
    gt = _keys(gt_coords)
    gt["gt"] = gt_labels
    matched = gt.merge(pred, on=["x", "y", "z"], how="inner")

    confusion = np.zeros((num_classes, num_classes + 1), dtype=np.int64)
    np.add.at(confusion, (matched["gt"].to_numpy(), matched["label"].to_numpy()), 1)

    distinct = matched.drop_duplicates(subset=["x", "y", "z", "gt"])
    hits = distinct[distinct["gt"] == distinct["label"]]["gt"].to_numpy()
    acc_correct = np.bincount(hits, minlength=num_classes)
    gt_count = np.bincount(gt_labels, minlength=num_classes)
    return confusion, acc_correct, gt_count


def iou_from_confusion(confusion):
    """Per-class IoU from a (C, C + 1) confusion matrix; NaN where a class is absent."""
    num_classes = confusion.shape[0]
    tp = np.diag(confusion[:, :num_classes]).astype(float)
    fp = confusion[:, :num_classes].sum(axis=0) - tp
    fn = confusion.sum(axis=1) - tp
    denom = tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, tp / denom, np.nan)


def aggregate(rooms, protocol="individual"):
    """Combine per-room statistics.

    Args:
        rooms: list of dicts with keys ``area``, ``room``, ``confusion``,
            ``acc_correct`` and ``gt_count`` (from ``room_statistics``).
        protocol: "individual" or "full", see the module docstring.

    Returns:
        dict with mIoU, mAcc (in %), per-class IoU and accuracy, and the rooms used.
    """
    if protocol == "full":
        chosen = {}
        for r in rooms:  # each room once; area_5b's copy of a shared room wins
            if r["room"] not in chosen or r["area"] == "area_5b":
                chosen[r["room"]] = r
        used = sorted(chosen.values(), key=lambda r: (r["area"], r["room"]))
        confusion = sum(r["confusion"] for r in used)
        iou = iou_from_confusion(confusion)
        gt_total = confusion.sum(axis=1).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            acc = np.where(gt_total > 0, np.diag(confusion[:, :len(iou)]) / gt_total, np.nan)
        miou, macc = np.nanmean(iou), np.nanmean(acc)
    elif protocol == "individual":
        used = [r for r in rooms if r["room"] not in SHARED_AREA5_ROOMS]
        ious = np.stack([iou_from_confusion(r["confusion"]) for r in used])
        with np.errstate(invalid="ignore", divide="ignore"):
            accs = np.stack([np.where(r["gt_count"] > 0, r["acc_correct"] / r["gt_count"], np.nan) for r in used])
        with warnings.catch_warnings():  # classes absent from every room stay NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            iou, acc = np.nanmean(ious, axis=0), np.nanmean(accs, axis=0)
        miou, macc = np.nanmean(ious), np.nanmean(accs)
    else:
        raise ValueError(f"unknown protocol {protocol!r}")
    return {"protocol": protocol, "mIoU": 100 * miou, "mAcc": 100 * macc,
            "IoU": {c: 100 * v for c, v in zip(CLASSES, iou)},
            "Acc": {c: 100 * v for c, v in zip(CLASSES, acc)},
            "rooms": [f"{r['area']}/{r['room']}" for r in used]}
