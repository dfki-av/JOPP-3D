#!/usr/bin/env python
"""JOPP-3D semantic alignment: per-proposal CLIP embeddings from tangent views.

Reads <scene>/tangent/, the scene point cloud and <scene>/proposals/<proposals>.npz.
Writes <scene>/features/<proposals>.npy, shape (num_proposals, 768).

Example:
    python scripts/compute_features.py --scene-dirs data/s3dis/area_5a/office_20 \\
        --proposals mask3d_release --sam-checkpoint checkpoints/sam_vit_h_4b8939.pth
"""
import argparse
import time

import numpy as np

from jopp3d import pipeline, scene
from jopp3d.alignment.extractor import FeatureExtractor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene-dirs", nargs="+", required=True)
    ap.add_argument("--proposals", default="mask3d_release", help="stem of <scene>/proposals/<name>.npz")
    ap.add_argument("--pointcloud", choices=sorted(scene.POINTCLOUDS), default="dataset",
                    help="cloud the proposals are defined on")
    pipeline.add_alignment_args(ap)
    args = ap.parse_args()

    extractor = FeatureExtractor(args.sam_checkpoint, args.sam_model_type, args.clip_model, args.device)
    for scene_dir in args.scene_dirs:
        t0 = time.time()
        features = pipeline.compute_features(extractor, scene_dir, args.proposals, args.pointcloud,
                                             **pipeline.alignment_params(args))
        seen = int((np.abs(features).sum(axis=1) > 0).sum())
        print(f"{scene_dir}: {seen}/{features.shape[0]} proposals embedded, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
