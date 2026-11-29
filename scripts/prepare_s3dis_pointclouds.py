#!/usr/bin/env python
"""Convert S3DIS room point clouds (txt) to PLY.

Every point is kept, in file order, because the precomputed instance proposals
index the points of these clouds.

Example:
    python scripts/prepare_s3dis_pointclouds.py --s3dis-root /data/Stanford3dDataset_v1.2_Aligned \\
        --area area_5a --out-dir data/s3dis/area_5a --scenes office_20 hallway_8
"""
import argparse
import os

from tqdm import tqdm

from jopp3d import pipeline, scene


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s3dis-root", required=True, help="Stanford3dDataset_v1.2_Aligned directory")
    ap.add_argument("--area", required=True, help="e.g. area_5a (area_5a and area_5b both read Area_5)")
    ap.add_argument("--out-dir", required=True, help="writes <out-dir>/<scene>/pointcloud.ply")
    ap.add_argument("--scenes", nargs="*",
                    help="scenes to convert (default: every scene directory already in --out-dir)")
    args = ap.parse_args()

    for name in tqdm(args.scenes or scene.list_scenes(args.out_dir), desc=args.area):
        pipeline.prepare_dataset_pointcloud(args.s3dis_root, args.area, name, os.path.join(args.out_dir, name))


if __name__ == "__main__":
    main()
