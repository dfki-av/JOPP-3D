#!/usr/bin/env python
"""Transfer Mask3D's released S3DIS instance predictions onto the S3DIS room clouds.

For each scene this fetches Mask3D's visualization files (once) and writes
``<data-dir>/<scene>/proposals/mask3d_release.npz``, aligned point-for-point
with ``<data-dir>/<scene>/pointcloud.ply`` (scripts/prepare_s3dis_pointclouds.py).

Example:
    python scripts/convert_mask3d_release.py --s3dis-root /data/Stanford3dDataset_v1.2_Aligned \\
        --area area_5a --data-dir data/s3dis/area_5a --download-dir data/s3dis/mask3d_release_download
"""
import argparse
import os

from tqdm import tqdm

from jopp3d import pipeline, scene


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s3dis-root", required=True, help="Stanford3dDataset_v1.2_Aligned directory")
    ap.add_argument("--area", required=True, help="e.g. area_5a")
    ap.add_argument("--data-dir", required=True, help="directory with one prepared sub-directory per scene")
    ap.add_argument("--download-dir", required=True, help="cache for the downloaded visualization files")
    ap.add_argument("--scenes", nargs="*", help="default: every scene in --data-dir")
    args = ap.parse_args()

    failed = []
    for name in tqdm(args.scenes or scene.list_scenes(args.data_dir), desc=args.area):
        try:
            pipeline.release_proposals(args.s3dis_root, args.area, name, os.path.join(args.data_dir, name),
                                       args.download_dir)
        except ValueError as err:
            failed.append(name)
            tqdm.write(f"skipped {name}: {err}")
    if failed:
        raise SystemExit(f"{len(failed)} scene(s) failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
