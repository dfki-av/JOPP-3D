#!/usr/bin/env python
"""Propagate 3D semantics onto the panoramas of Stanford-2D-3D-S.

For every panorama, writes <data-dir>/<scene>/panorama/<proposals>/<camera>.png:
uint8 class indices, 255 where the panorama has no depth. Uses the 3D
predictions of all scenes of the area (scripts/query.py eval), so panoramas
can take labels from the rooms they see into (depth correspondence).

Example:
    python scripts/project_to_panoramas.py --pano-dir /data/stanford-2d-3d-s/area_5a/pano \\
        --area area_5a --data-dir data/s3dis/area_5a
"""
import argparse

from jopp3d import pipeline, scene


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pano-dir", required=True, help="<area>/pano directory of Stanford-2D-3D-S")
    ap.add_argument("--area", required=True)
    ap.add_argument("--data-dir", required=True, help="processed scenes of this area")
    ap.add_argument("--proposals", default="mask3d_release")
    ap.add_argument("--pointcloud", choices=sorted(scene.POINTCLOUDS), default="dataset")
    ap.add_argument("--scenes", nargs="*", help="only write the panoramas of these scenes")
    ap.add_argument("--no-depth-correspondence", action="store_true",
                    help="label each panorama from its own scene only")
    ap.add_argument("--save-color", action="store_true", help="also write a coloured preview")
    args = ap.parse_args()
    pipeline.project_panoramas(args.pano_dir, args.area, args.data_dir, args.proposals, args.pointcloud,
                               args.scenes, not args.no_depth_correspondence, args.save_color)


if __name__ == "__main__":
    main()
