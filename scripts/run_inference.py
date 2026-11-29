#!/usr/bin/env python
"""Run the JOPP-3D pipeline on the scenes of one Stanford-2D-3D-S area.

Stages: tangent decomposition -> point cloud -> class-agnostic 3D proposals ->
semantic alignment -> querying -> 3D-to-panorama propagation.

Two switches choose the point cloud and the proposals:
    --no-reconstruct --no-mask3d   S3DIS room cloud, precomputed proposals
                                   (Mask3D's released S3DIS predictions)
    --no-reconstruct --mask3d      S3DIS room cloud, Mask3D run from scratch
    --reconstruct --mask3d         cloud reconstructed from the tangent views,
                                   Mask3D run from scratch
Precomputed proposals exist only for the dataset point clouds, so --reconstruct
implies --mask3d. Switches left out are asked for in a terminal; otherwise the
first setting is used.

--model jopp3d_f replaces the Mask3D proposals with SAM masks lifted and merged in
3D (JOPP-3D(f), no 3D training), on either point cloud.

Tangent views, point clouds, proposals and features that already exist are reused
unless --overwrite is given; querying and the panoramas are always redone.

Example:
    python scripts/run_inference.py --stanford-root /data/stanford-2d-3d-s \\
        --s3dis-root /data/Stanford3dDataset_v1.2_Aligned --area area_5a --data-dir data/s3dis \\
        --sam-checkpoint checkpoints/sam_vit_h_4b8939.pth --no-reconstruct --no-mask3d
"""
import argparse
import os
import sys

from tqdm import tqdm

from jopp3d import pipeline, scene
from jopp3d.datasets import stanford2d3ds
from jopp3d.tangent import FACE_SETS, TangentSpec

STAGES = ("tangent", "pointcloud", "proposals", "features", "semantics", "panoramas")
DEFAULT_QUERIES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "queries", "s3dis.csv")


def switch(ap, name, help_on):
    group = ap.add_mutually_exclusive_group()
    group.add_argument(f"--{name}", dest=name.replace("-", "_"), action="store_true", default=None, help=help_on)
    group.add_argument(f"--no-{name}", dest=name.replace("-", "_"), action="store_false")


def ask(question, default=False):
    if not sys.stdin.isatty():
        return default
    answer = input(f"{question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    return default if not answer else answer.startswith("y")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stanford-root", required=True, help="Stanford-2D-3D-S root with <area>/pano/")
    ap.add_argument("--pano-subdir", default="pano", help="panorama folder inside each area")
    ap.add_argument("--s3dis-root", help="Stanford3dDataset_v1.2_Aligned; needed for the dataset point clouds")
    ap.add_argument("--area", required=True, help="e.g. area_5a")
    ap.add_argument("--scenes", nargs="*", help="default: every scene of the area")
    ap.add_argument("--data-dir", default="data/s3dis", help="outputs go to <data-dir>/<area>/<scene>/")
    ap.add_argument("--model", choices=["jopp3d", "jopp3d_f"], default="jopp3d",
                    help="jopp3d: Mask3D proposals; jopp3d_f: SAM masks merged in 3D")
    switch(ap, "reconstruct", "use the point cloud reconstructed from the tangent views")
    switch(ap, "mask3d", "run Mask3D from scratch instead of using the precomputed proposals")
    ap.add_argument("--mask3d-checkpoint", help="Mask3D checkpoint, e.g. area5_scannet_pretrained.ckpt")
    ap.add_argument("--download-dir", help="cache for Mask3D's released predictions "
                                           "(default: <data-dir>/mask3d_release_download)")
    ap.add_argument("--queries", default=DEFAULT_QUERIES, help="query file for the semantic segmentation")
    ap.add_argument("--stages", default=",".join(STAGES), help=f"comma-separated subset of {','.join(STAGES)}")
    ap.add_argument("--overwrite", action="store_true", help="recompute outputs that already exist")
    ap.add_argument("--faces", choices=sorted(FACE_SETS), default="middle", help="tangent faces used for alignment")
    ap.add_argument("--voxel-size", type=float, default=0.02, help="voxel size of the reconstruction, metres")
    ap.add_argument("--no-depth-correspondence", action="store_true")
    pipeline.add_alignment_args(ap, require_sam=False)
    args = ap.parse_args()

    stages = [s for s in args.stages.split(",") if s]
    unknown = set(stages) - set(STAGES)
    if unknown:
        ap.error(f"unknown stages {sorted(unknown)}")
    reconstruct = args.reconstruct if args.reconstruct is not None else ask(
        "Reconstruct the point clouds from the tangent views?")
    pointcloud = "reconstructed" if reconstruct else "dataset"
    if args.model == "jopp3d_f":
        if args.mask3d is not None:
            ap.error("--mask3d / --no-mask3d apply to --model jopp3d only")
        mask3d, source = False, "sam3d"
    else:
        if reconstruct and args.mask3d is False:
            ap.error("precomputed proposals exist only for the dataset point clouds; --reconstruct needs --mask3d")
        mask3d = True if reconstruct else (args.mask3d if args.mask3d is not None else ask(
            "Run Mask3D from scratch instead of using the precomputed proposals?"))
        source = "mask3d" if mask3d else "precomputed"
    proposals = pipeline.proposal_set(pointcloud, source)
    if not args.s3dis_root and ((not reconstruct and "pointcloud" in stages)
                                or (source == "precomputed" and "proposals" in stages)):
        ap.error("--s3dis-root is needed for the dataset point clouds and the precomputed proposals")
    if mask3d and "proposals" in stages and not args.mask3d_checkpoint:
        ap.error("--mask3d-checkpoint is needed to run Mask3D")
    if not args.sam_checkpoint and ("features" in stages or (source == "sam3d" and "proposals" in stages)):
        ap.error("--sam-checkpoint is needed for SAM (semantic alignment, JOPP-3D(f) proposals)")

    pano_dir = os.path.join(args.stanford_root, args.area, args.pano_subdir)
    area_dir = os.path.join(args.data_dir, args.area)
    panoramas = stanford2d3ds.list_panoramas(pano_dir, args.scenes)
    if not panoramas:
        raise SystemExit(f"no panoramas found under {pano_dir}")
    spec = TangentSpec()
    print(f"{args.area}: {len(panoramas)} scenes, point cloud: {pointcloud}, proposals: {proposals}")

    def todo(path):
        return args.overwrite or not os.path.exists(path)

    def scene_dirs():
        return [(name, os.path.join(area_dir, name)) for name in panoramas]

    if "tangent" in stages:
        for name, d in tqdm(scene_dirs(), desc="tangent views"):
            if todo(os.path.join(d, "tangent", "views.txt")):
                pipeline.decompose(panoramas[name], d, args.area, spec, args.faces)
    if "pointcloud" in stages:
        for name, d in tqdm(scene_dirs(), desc="point clouds"):
            if todo(scene.pointcloud_path(d, pointcloud)):
                if reconstruct:
                    pipeline.reconstruct_pointcloud(d, args.voxel_size, spec)
                else:
                    pipeline.prepare_dataset_pointcloud(args.s3dis_root, args.area, name, d)
    if "proposals" in stages:
        download_dir = args.download_dir or os.path.join(args.data_dir, "mask3d_release_download")
        generator = None
        for name, d in tqdm(scene_dirs(), desc="proposals"):
            if todo(scene.proposals_path(d, proposals)):
                if source == "sam3d":
                    generator = generator or pipeline.sam_mask_generator(args.sam_checkpoint, args.sam_model_type,
                                                                         args.device)
                    pipeline.sam3d_proposals(d, name, pointcloud, generator)
                elif mask3d:
                    pipeline.mask3d_proposals(d, pointcloud, args.mask3d_checkpoint)
                else:
                    pipeline.release_proposals(args.s3dis_root, args.area, name, d, download_dir)
        del generator
    if "features" in stages:
        from jopp3d.alignment.extractor import FeatureExtractor
        extractor = None
        for name, d in tqdm(scene_dirs(), desc="semantic alignment"):
            if todo(scene.features_path(d, proposals)):
                extractor = extractor or FeatureExtractor(args.sam_checkpoint, args.sam_model_type,
                                                          args.clip_model, args.device)
                pipeline.compute_features(extractor, d, proposals, pointcloud, **pipeline.alignment_params(args))
        del extractor
    if "semantics" in stages:
        from jopp3d.query import TextEncoder, read_queries
        queries, encoder = read_queries(args.queries), TextEncoder(args.clip_model)
        for name, d in tqdm(scene_dirs(), desc="querying"):
            pipeline.segment(encoder, d, proposals, queries, pointcloud, save_ply=True)
    if "panoramas" in stages:
        pipeline.project_panoramas(pano_dir, args.area, area_dir, proposals, pointcloud, list(panoramas),
                                   not args.no_depth_correspondence)

    print(f"\ndone. 3D semantics: {area_dir}/<scene>/semantics/{proposals}.npy, "
          f"panoramas: {area_dir}/<scene>/panorama/{proposals}/")
    print(f"evaluate with: scripts/evaluate.py --data-dir {args.data_dir} --areas {args.area} --proposals {proposals}"
          f" --pointcloud {pointcloud} --s3dis-root <S3DIS>  and  scripts/evaluate_panoramas.py")


if __name__ == "__main__":
    main()
