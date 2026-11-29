#!/usr/bin/env python
"""Panoramic semantic segmentation metrics on Stanford-2D-3D-S.

Scores <data-dir>/<area>/<scene>/panorama/<proposals>/<camera>.png against the
semantic panoramas of Stanford-2D-3D-S, with the IoU pooled over all
panoramas of the given areas. Needs the dataset's semantic_labels.json.

Example:
    python scripts/evaluate_panoramas.py --stanford-root /data/stanford-2d-3d-s \\
        --semantic-labels /data/stanford-2d-3d-s/semantic_labels.json --data-dir data/s3dis
"""
import argparse
import json
import os

import cv2
import numpy as np
from tqdm import tqdm

from jopp3d.datasets import s3dis, stanford2d3ds
from jopp3d.evaluation.panoramic import iou, pixel_confusion


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stanford-root", required=True, help="contains <area>/<pano-subdir>/semantic/")
    ap.add_argument("--semantic-labels", required=True, help="Stanford-2D-3D-S semantic_labels.json")
    ap.add_argument("--data-dir", required=True, help="contains one directory per area")
    ap.add_argument("--areas", nargs="+", default=["area_5a", "area_5b"])
    ap.add_argument("--pano-subdir", default="pano", help="panorama folder inside each area")
    ap.add_argument("--proposals", default="mask3d_release")
    ap.add_argument("--out", help="write the metrics as JSON")
    args = ap.parse_args()

    classes = list(s3dis.CLASSES)
    table = stanford2d3ds.instance_class_table(args.semantic_labels, classes)
    confusion = np.zeros((len(classes) + 1, len(classes) + 1), dtype=np.int64)
    count = 0
    for area in args.areas:
        pano_dir = os.path.join(args.stanford_root, area, args.pano_subdir)
        for name, panos in tqdm(stanford2d3ds.list_panoramas(pano_dir).items(), desc=area):
            pred_dir = os.path.join(args.data_dir, area, name, "panorama", args.proposals)
            for pano in panos:
                pred_path = os.path.join(pred_dir, pano.camera + ".png")
                if not os.path.exists(pred_path):
                    tqdm.write(f"no prediction for {area}/{name}/{pano.camera}, skipped")
                    continue
                gt = stanford2d3ds.read_semantic_gt(pano.semantic, table)
                confusion += pixel_confusion(cv2.imread(pred_path, cv2.IMREAD_UNCHANGED), gt, len(classes))
                count += 1
    if not count:
        raise SystemExit("nothing to evaluate")

    per_class = iou(confusion)
    print(f"\n{count} panoramas")
    print(f"{'class':10s} {'IoU':>6s}")
    for c, v in zip(classes, per_class):
        print(f"{c:10s} {v * 100:6.1f}")
    print(f"{'mean':10s} {np.nanmean(per_class) * 100:6.1f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"panoramas": count, "mIoU": np.nanmean(per_class) * 100,
                       "IoU": dict(zip(classes, (per_class * 100).tolist()))}, f, indent=2)


if __name__ == "__main__":
    main()
