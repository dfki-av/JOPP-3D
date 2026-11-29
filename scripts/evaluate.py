#!/usr/bin/env python
"""3D semantic segmentation metrics on S3DIS.

Scores <data-dir>/<area>/<scene>/semantics/<proposals>.npy against the S3DIS
annotations. Predictions on a reconstructed cloud are first moved to the
annotated points by nearest neighbour.

--protocol individual (default) scores every room on its own and
averages over the (room x class) matrix. The rooms captured in both area_5a and
area_5b are left out. --protocol full pools the points of all rooms, counting each
room once.

Example:
    python scripts/evaluate.py --s3dis-root /data/Stanford3dDataset_v1.2_Aligned \\
        --data-dir data/s3dis --areas area_5a area_5b
"""
import argparse
import json
import os

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from tqdm import tqdm

from jopp3d import scene
from jopp3d.datasets import s3dis
from jopp3d.evaluation.semantic3d import aggregate, load_room_gt, room_statistics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s3dis-root", required=True, help="Stanford3dDataset_v1.2_Aligned directory")
    ap.add_argument("--data-dir", required=True, help="contains one directory per area")
    ap.add_argument("--areas", nargs="+", default=["area_5a", "area_5b"])
    ap.add_argument("--proposals", default="mask3d_release")
    ap.add_argument("--pointcloud", choices=sorted(scene.POINTCLOUDS), default="dataset")
    ap.add_argument("--protocol", choices=["individual", "full"], default="individual")
    ap.add_argument("--out", help="write the metrics as JSON")
    args = ap.parse_args()

    rooms = []
    for area in args.areas:
        area_dir = os.path.join(args.data_dir, area)
        for room in tqdm(scene.list_scenes(area_dir), desc=area):
            scene_dir = os.path.join(area_dir, room)
            pred_path = scene.semantics_path(scene_dir, args.proposals)
            if not os.path.exists(pred_path):
                tqdm.write(f"no predictions for {area}/{room}, skipped")
                continue
            labels = np.load(pred_path)
            points = np.asarray(o3d.io.read_point_cloud(scene.pointcloud_path(scene_dir, args.pointcloud)).points)
            gt_dir = os.path.join(os.path.dirname(s3dis.room_txt(args.s3dis_root, area, room)), "Annotations")
            gt_coords, gt_labels = load_room_gt(gt_dir)
            if args.pointcloud == "reconstructed":
                points, labels = gt_coords, labels[cKDTree(points).query(gt_coords, k=1)[1]]
            confusion, acc_correct, gt_count = room_statistics(gt_coords, gt_labels, points, labels)
            rooms.append({"area": area, "room": room, "confusion": confusion,
                          "acc_correct": acc_correct, "gt_count": gt_count})
    if not rooms:
        raise SystemExit("nothing to evaluate")

    result = aggregate(rooms, args.protocol)
    print(f"\nprotocol={args.protocol}, {len(result['rooms'])} rooms")
    print(f"{'class':10s} {'IoU':>6s} {'Acc':>6s}")
    for c in s3dis.CLASSES:
        print(f"{c:10s} {result['IoU'][c]:6.1f} {result['Acc'][c]:6.1f}")
    print(f"{'mean':10s} {result['mIoU']:6.1f} {result['mAcc']:6.1f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
