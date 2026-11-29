#!/usr/bin/env python
"""JOPP-3D(f) proposals: SAM masks of the tangent views, lifted and merged in 3D (no 3D training).

Writes <scene>/proposals/sam3d.npz (dataset cloud) or sam3d_reconstructed.npz
(reconstructed cloud). SAM's 2D masks are cached in <scene>/proposals/sam3d_2d/.

Example:
    python scripts/compute_sam3d_proposals.py --scene-dirs data/s3dis/area_5a/office_20 \\
        --sam-checkpoint checkpoints/sam_vit_h_4b8939.pth
"""
import argparse
import os

import torch

from jopp3d import pipeline, scene


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene-dirs", nargs="+", required=True)
    ap.add_argument("--pointcloud", choices=sorted(scene.POINTCLOUDS), default="dataset")
    ap.add_argument("--sam-checkpoint", required=True)
    ap.add_argument("--sam-model-type", default="vit_h")
    ap.add_argument("--voxel-size", type=float, default=0.02)
    ap.add_argument("--local-ratio", type=float, default=0.2, help="merge ratio within a panorama")
    ap.add_argument("--global-ratio", type=float, default=0.2, help="merge ratio across panoramas")
    ap.add_argument("--hallway-factor", type=float, default=2.0, help="global ratio multiplier for hallways")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    generator = pipeline.sam_mask_generator(args.sam_checkpoint, args.sam_model_type, args.device)
    for scene_dir in args.scene_dirs:
        room = os.path.basename(os.path.normpath(scene_dir))
        masks = pipeline.sam3d_proposals(scene_dir, room, args.pointcloud, generator, args.voxel_size,
                                         args.local_ratio, args.global_ratio, args.hallway_factor)
        print(f"{scene_dir}: {masks.shape[1]} proposals")


if __name__ == "__main__":
    main()
