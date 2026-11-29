#!/usr/bin/env python
"""Open-vocabulary querying of a processed scene.

eval         paint the queries of a query file in order and write the full-scene
             semantic segmentation to <scene>/semantics/<proposals>.npy (+ .ply)
interactive  type prompts with a number of proposals (-n) or a similarity threshold (-c)

Examples:
    python scripts/query.py eval --scene-dirs data/s3dis/area_5a/* --queries configs/queries/s3dis.csv
    python scripts/query.py interactive --scene-dir data/s3dis/area_5a/office_20 --show
"""
import argparse
import os

from tqdm import tqdm

from jopp3d import pipeline, scene
from jopp3d.query import TextEncoder, read_queries
from jopp3d.query.interactive import InteractiveSession

DEFAULT_QUERIES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "queries", "s3dis.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--proposals", default="mask3d_release", help="proposal set name")
    common.add_argument("--pointcloud", choices=sorted(scene.POINTCLOUDS), default="dataset")
    common.add_argument("--clip-model", default="ViT-L/14@336px")

    ev = sub.add_parser("eval", parents=[common], help="full-scene segmentation from a query file")
    ev.add_argument("--scene-dirs", nargs="+", required=True)
    ev.add_argument("--queries", default=DEFAULT_QUERIES)
    ev.add_argument("--dataset", choices=sorted(pipeline.DATASETS), default="s3dis",
                    help="class list of the query labels")
    ev.add_argument("--save-ply", action="store_true", help="also write a coloured semantic cloud")

    it = sub.add_parser("interactive", parents=[common], help="query a scene from the command line")
    it.add_argument("--scene-dir", required=True)
    it.add_argument("--show", action="store_true", help="open a viewer after every query")

    args = ap.parse_args()
    encoder = TextEncoder(args.clip_model)
    if args.mode == "eval":
        queries = read_queries(args.queries)
        for scene_dir in tqdm(args.scene_dirs, desc="query"):
            pipeline.segment(encoder, scene_dir, args.proposals, queries, args.pointcloud, args.dataset,
                             args.save_ply)
    else:
        points, masks, features = pipeline.load_scene(args.scene_dir, args.proposals, args.pointcloud)
        InteractiveSession(points, masks, features, encoder,
                           out_dir=os.path.join(args.scene_dir, "semantics")).run(show=args.show)


if __name__ == "__main__":
    main()
