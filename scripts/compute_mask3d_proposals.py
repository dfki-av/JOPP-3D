#!/usr/bin/env python
"""Run Mask3D from scratch on processed scenes.

Writes <scene>/proposals/mask3d.npz for the dataset cloud, or
<scene>/proposals/mask3d_reconstructed.npz for the cloud reconstructed from
the tangent views (scripts/decompose_panoramas.py --reconstruct).

Example:
    python scripts/compute_mask3d_proposals.py --scene-dirs data/s3dis/area_5a/office_20 \\
        --pointcloud reconstructed --checkpoint checkpoints/area5_scannet_pretrained.ckpt
"""
import argparse

from jopp3d import pipeline, scene


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene-dirs", nargs="+", required=True)
    ap.add_argument("--pointcloud", choices=sorted(scene.POINTCLOUDS), default="reconstructed")
    ap.add_argument("--checkpoint", required=True, help="Mask3D checkpoint (S3DIS: area5_scannet_pretrained.ckpt)")
    ap.add_argument("--num-queries", type=int, default=100)
    ap.add_argument("--num-labels", type=int, default=13,
                    help="classes the checkpoint predicts (S3DIS: 13; the class head adds no-object)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for scene_dir in args.scene_dirs:
        masks = pipeline.mask3d_proposals(scene_dir, args.pointcloud, args.checkpoint, args.num_queries,
                                          args.num_labels, args.seed)
        print(f"{scene_dir}: {masks.shape[1]} proposals covering {masks.any(axis=1).mean() * 100:.1f}% of points")


if __name__ == "__main__":
    main()
