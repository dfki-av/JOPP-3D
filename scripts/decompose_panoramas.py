#!/usr/bin/env python
"""Tangential decomposition of Stanford-2D-3D-S panoramas.

Writes, per scene, all 20 tangent views of every panorama plus the list of
views used for semantic alignment. With --reconstruct it also writes the scene
point cloud rebuilt from the tangent views.

Example:
    python scripts/decompose_panoramas.py --pano-dir /data/stanford-2d-3d-s/area_5a/pano \\
        --area area_5a --out-dir data/s3dis/area_5a --scenes office_20
"""
import argparse
import os

from tqdm import tqdm

from jopp3d import pipeline
from jopp3d.datasets import stanford2d3ds
from jopp3d.tangent import FACE_SETS, TangentSpec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pano-dir", required=True, help="<area>/pano directory of Stanford-2D-3D-S")
    ap.add_argument("--area", required=True, help="e.g. area_5a; area_5b is aligned to the S3DIS frame")
    ap.add_argument("--out-dir", required=True, help="one sub-directory per scene is created here")
    ap.add_argument("--scenes", nargs="*", help="restrict to these scenes (default: all)")
    ap.add_argument("--faces", choices=sorted(FACE_SETS), default="middle",
                    help="faces used for semantic alignment (default: middle, the two middle rings)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fov", type=float, default=100.0, help="horizontal FoV of a tangent view, degrees")
    ap.add_argument("--max-depth", type=float, default=10.0, help="metres; deeper panorama pixels are dropped")
    ap.add_argument("--reconstruct", action="store_true", help="also write pointcloud_reconstructed.ply")
    ap.add_argument("--voxel-size", type=float, default=0.02, help="voxel size of the reconstruction, metres")
    args = ap.parse_args()

    spec = TangentSpec(width=args.width, height=args.height, fov_deg=args.fov, max_depth=args.max_depth)
    scenes = stanford2d3ds.list_panoramas(args.pano_dir, args.scenes)
    if not scenes:
        raise SystemExit(f"no panoramas found under {args.pano_dir}")
    for name, panoramas in tqdm(scenes.items(), desc=args.area):
        scene_dir = os.path.join(args.out_dir, name)
        pipeline.decompose(panoramas, scene_dir, args.area, spec, args.faces)
        if args.reconstruct:
            pipeline.reconstruct_pointcloud(scene_dir, args.voxel_size, spec)


if __name__ == "__main__":
    main()
