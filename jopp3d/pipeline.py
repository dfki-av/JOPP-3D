"""Per-scene stages of the JOPP-3D pipeline, shared by scripts/ and run_inference.py.

The stages run in this order: tangent views, point cloud (the S3DIS room cloud or
one reconstructed from the tangent views), class-agnostic proposals (Mask3D's
released S3DIS predictions, Mask3D run from scratch, or SAM masks merged in 3D),
semantic alignment, querying and panoramas.
"""
import os

import cv2
import numpy as np
import open3d as o3d
from tqdm import tqdm

from jopp3d import scene as layout
from jopp3d.datasets import s3dis, stanford2d3ds
from jopp3d.tangent import TangentSpec
from jopp3d.tangent.scene import PanoramaInput, decompose_scene, reconstruct_scene_from_views

# (point cloud, proposal source) -> proposal set name
PROPOSAL_SETS = {
    ("dataset", "precomputed"): "mask3d_release",   # JOPP-3D
    ("dataset", "mask3d"): "mask3d",                 # JOPP-3D
    ("reconstructed", "mask3d"): "mask3d_reconstructed",
    ("dataset", "sam3d"): "sam3d",                   # JOPP-3D(f)
    ("reconstructed", "sam3d"): "sam3d_reconstructed",
}


def proposal_set(pointcloud, proposals):
    try:
        return PROPOSAL_SETS[(pointcloud, proposals)]
    except KeyError:
        raise ValueError("precomputed proposals exist only for the dataset point cloud; "
                         "run Mask3D (proposals=mask3d) on a reconstructed cloud") from None


# --- tangent views and point clouds -------------------------------------------------

def stanford_inputs(panoramas, spec):
    for pano in panoramas:
        bgr = cv2.imread(pano.rgb)
        yield PanoramaInput(camera=pano.camera, bgr=bgr,
                            depth=stanford2d3ds.read_depth(pano.depth, spec.depth_scale),
                            cam_to_world=stanford2d3ds.tangent_frame_pose(pano.pose),
                            invalid_mask=stanford2d3ds.black_border_mask(bgr))


def decompose(panoramas, scene_dir, area, spec=None, faces="middle"):
    spec = spec or TangentSpec()
    return decompose_scene(stanford_inputs(panoramas, spec), scene_dir, spec, faces,
                           stanford2d3ds.area_alignment(area))


def reconstruct_pointcloud(scene_dir, voxel_size=0.02, spec=None):
    cloud = reconstruct_scene_from_views(scene_dir, voxel_size, spec)
    o3d.io.write_point_cloud(layout.pointcloud_path(scene_dir, "reconstructed"), cloud)
    return cloud


def prepare_dataset_pointcloud(s3dis_root, area, room, scene_dir):
    cloud = s3dis.txt_to_pointcloud(s3dis.room_txt(s3dis_root, area, room))
    os.makedirs(scene_dir, exist_ok=True)
    o3d.io.write_point_cloud(layout.pointcloud_path(scene_dir, "dataset"), cloud)
    return cloud


# --- proposals ------------------------------------------------------------------------

def release_proposals(s3dis_root, area, room, scene_dir, download_dir):
    """Mask3D's released S3DIS predictions, transferred onto the dataset cloud."""
    from jopp3d.proposals import save_masks
    from jopp3d.proposals.mask3d_release import download_room, transfer_to_room
    number = area.split("_")[1].rstrip("ab")
    viz_dir = os.path.join(download_dir, f"Area_{number}_{room}")
    download_room(number, room, viz_dir)
    num_points = len(o3d.io.read_point_cloud(layout.pointcloud_path(scene_dir, "dataset")).points)
    annotations = os.path.join(os.path.dirname(s3dis.room_txt(s3dis_root, area, room)), "Annotations")
    masks = transfer_to_room(viz_dir, annotations, num_points)
    out = layout.proposals_path(scene_dir, "mask3d_release")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_masks(out, masks)
    return masks


def mask3d_proposals(scene_dir, pointcloud, checkpoint, num_queries=100, num_labels=13, seed=0):
    from jopp3d.proposals.mask3d import run_mask3d
    name = proposal_set(pointcloud, "mask3d")
    out = layout.proposals_path(scene_dir, name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    return run_mask3d(layout.pointcloud_path(scene_dir, pointcloud), checkpoint, out, num_queries, num_labels,
                      work_dir=os.path.join(scene_dir, "proposals", f"{name}_work"), seed=seed)


def sam_mask_generator(checkpoint, model_type="vit_h", device="cuda"):
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    return SamAutomaticMaskGenerator(sam_model_registry[model_type](checkpoint=checkpoint).to(device=device))


def sam3d_proposals(scene_dir, room, pointcloud, mask_generator, voxel_size=0.02, local_ratio=0.2,
                    global_ratio=0.2, hallway_factor=2.0, cache_2d=True):
    """JOPP-3D(f) proposals from SAM masks of the alignment views (see jopp3d.proposals.sam3d).

    SAM's 2D groups are cached in <scene>/proposals/sam3d_2d/ so the merging can be
    re-run without SAM. Hallways use ``hallway_factor`` times the global merge ratio.
    """
    from collections import OrderedDict

    from jopp3d.proposals import save_masks
    from jopp3d.proposals.sam3d import lift_view, sam_groups
    from jopp3d.proposals.sam3d import sam3d_proposals as build
    from jopp3d.tangent.scene import read_view_names

    root = os.path.join(scene_dir, "tangent")
    K = np.loadtxt(os.path.join(root, "intrinsics.txt"))
    cache = os.path.join(scene_dir, "proposals", "sam3d_2d")
    os.makedirs(cache, exist_ok=True)
    by_camera = OrderedDict()
    for name in read_view_names(scene_dir, "align"):
        by_camera.setdefault(name.rsplit("_", 1)[0], []).append(name)
    panoramas = []
    for camera, names in tqdm(by_camera.items(), desc=f"SAM {room}", leave=False):
        lifted = []
        for name in names:
            bgr = cv2.imread(os.path.join(root, "rgb", name + ".png"))
            depth = cv2.imread(os.path.join(root, "depth", name + ".png"), -1)
            pose = np.loadtxt(os.path.join(root, "pose", name + ".txt"))
            cached = os.path.join(cache, name + ".png")
            if cache_2d and os.path.exists(cached):
                groups = cv2.imread(cached, -1).astype(int) - 1
            else:
                groups = sam_groups(bgr, mask_generator)  # the BGR image goes to SAM, as in SAM3D
                if cache_2d:
                    cv2.imwrite(cached, (groups + 1).astype(np.uint16))
            lifted.append(lift_view(bgr, depth, K, pose, groups))
        panoramas.append(lifted)
    ratio = global_ratio * (hallway_factor if room.split("_")[0] == "hallway" else 1)
    points = np.asarray(o3d.io.read_point_cloud(layout.pointcloud_path(scene_dir, pointcloud)).points)
    masks = build(panoramas, points, voxel_size, local_ratio, ratio)
    save_masks(layout.proposals_path(scene_dir, proposal_set(pointcloud, "sam3d")), masks)
    return masks


# --- semantic alignment and querying -------------------------------------------------

ALIGNMENT_DEFAULTS = dict(top_k=5, vis_threshold=0.2, num_levels=3, expansion_ratio=0.1, num_random_rounds=10,
                          num_selected_points=5, min_mask_points=0, use_sam_mask=True, seed=0,
                          cache_embeddings=True, save_crops=False)


def add_alignment_args(ap, require_sam=True):
    """Command-line options of the semantic alignment stage."""
    import torch
    d = ALIGNMENT_DEFAULTS
    ap.add_argument("--sam-checkpoint", required=require_sam, help="SAM ViT-H checkpoint (sam_vit_h_4b8939.pth)")
    ap.add_argument("--sam-model-type", default="vit_h")
    ap.add_argument("--clip-model", default="ViT-L/14@336px")
    ap.add_argument("--top-k", type=int, default=d["top_k"], help="views per proposal (K)")
    ap.add_argument("--vis-threshold", type=float, default=d["vis_threshold"],
                    help="depth agreement for visibility, metres")
    ap.add_argument("--num-levels", type=int, default=d["num_levels"], help="crop box sizes per view")
    ap.add_argument("--expansion-ratio", type=float, default=d["expansion_ratio"])
    ap.add_argument("--num-random-rounds", type=int, default=d["num_random_rounds"], help="SAM prompting rounds")
    ap.add_argument("--num-selected-points", type=int, default=d["num_selected_points"],
                    help="SAM prompt points per round")
    ap.add_argument("--min-mask-points", type=int, default=d["min_mask_points"],
                    help="proposals this small get no embedding")
    ap.add_argument("--no-sam-mask", action="store_true", help="plain crops without SAM masking, as in OpenMask3D")
    ap.add_argument("--no-embedding-cache", action="store_true", help="re-encode each view for every proposal")
    ap.add_argument("--alignment-seed", type=int, default=d["seed"])
    ap.add_argument("--save-crops", action="store_true", help="write the CLIP crops to <scene>/features/crops/")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")


def alignment_params(args):
    return dict(top_k=args.top_k, vis_threshold=args.vis_threshold, num_levels=args.num_levels,
                expansion_ratio=args.expansion_ratio, num_random_rounds=args.num_random_rounds,
                num_selected_points=args.num_selected_points, min_mask_points=args.min_mask_points,
                use_sam_mask=not args.no_sam_mask, seed=args.alignment_seed,
                cache_embeddings=not args.no_embedding_cache, save_crops=args.save_crops)


def compute_features(extractor, scene_dir, proposals, pointcloud="dataset", **params):
    """JOPP-3D embedding of every proposal; ``extractor`` is an alignment.extractor.FeatureExtractor."""
    from jopp3d.alignment import ProposalVisibility, TangentViews
    from jopp3d.proposals import load_masks
    p = dict(ALIGNMENT_DEFAULTS, **params)
    points = np.asarray(o3d.io.read_point_cloud(layout.pointcloud_path(scene_dir, pointcloud)).points)
    masks = load_masks(layout.proposals_path(scene_dir, proposals))
    if masks.shape[0] != points.shape[0]:
        raise ValueError(f"{scene_dir}: proposals cover {masks.shape[0]} points, cloud has {points.shape[0]}")
    views = TangentViews(scene_dir)
    visibility = ProposalVisibility(points, masks, views, p["vis_threshold"], p["min_mask_points"])
    out = layout.features_path(scene_dir, proposals)
    features = extractor.extract(
        views, visibility, p["top_k"], p["num_levels"], p["expansion_ratio"], p["num_random_rounds"],
        p["num_selected_points"], use_sam_mask=p["use_sam_mask"], seed=p["seed"],
        cache_embeddings=p["cache_embeddings"],
        crops_dir=os.path.join(os.path.dirname(out), "crops") if p["save_crops"] else None)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out, features)
    return features


DATASETS = {"s3dis": (s3dis.CLASSES, s3dis.RESIDUAL_CLASS, s3dis.PALETTE)}


def load_scene(scene_dir, proposals, pointcloud="dataset"):
    from jopp3d.proposals import load_masks
    points = np.asarray(o3d.io.read_point_cloud(layout.pointcloud_path(scene_dir, pointcloud)).points)
    masks = load_masks(layout.proposals_path(scene_dir, proposals))
    features = np.load(layout.features_path(scene_dir, proposals))
    if masks.shape[0] != points.shape[0] or masks.shape[1] != features.shape[0]:
        raise ValueError(f"{scene_dir}: cloud {points.shape[0]} points, proposals {masks.shape}, "
                         f"features {features.shape} do not match")
    return points, masks, features


def segment(encoder, scene_dir, proposals, queries, pointcloud="dataset", dataset="s3dis", save_ply=False):
    """Full-scene semantic segmentation from a query list (``query.read_queries``)."""
    from jopp3d.query import segment_scene
    classes, residual, palette = DATASETS[dataset]
    points, masks, features = load_scene(scene_dir, proposals, pointcloud)
    labels = segment_scene(masks, features, queries, encoder, list(classes), residual)
    os.makedirs(os.path.join(scene_dir, "semantics"), exist_ok=True)
    np.save(layout.semantics_path(scene_dir, proposals), labels)
    if save_ply:
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        cloud.colors = o3d.utility.Vector3dVector(np.array([palette[c] for c in classes], dtype=float)[labels] / 255)
        o3d.io.write_point_cloud(layout.semantics_path(scene_dir, proposals, ".ply"), cloud)
    return labels


# --- panoramas -----------------------------------------------------------------------

def project_panoramas(pano_dir, area, area_dir, proposals, pointcloud="dataset", scenes=None,
                      depth_correspondence=True, save_color=False):
    """Write <area_dir>/<scene>/panorama/<proposals>/<camera>.png for every panorama of ``scenes``."""
    from jopp3d.panorama import SemanticClouds, propagate
    clouds = SemanticClouds()
    for name in tqdm(layout.list_scenes(area_dir), desc="loading 3D semantics", leave=False):
        scene_dir = os.path.join(area_dir, name)
        pred = layout.semantics_path(scene_dir, proposals)
        if os.path.exists(pred):
            points = np.asarray(o3d.io.read_point_cloud(layout.pointcloud_path(scene_dir, pointcloud)).points)
            clouds.add(name, points, np.load(pred))
    if not clouds.scenes:
        raise ValueError(f"no 3D semantics under {area_dir}")
    alignment = stanford2d3ds.area_alignment(area)
    palette = np.array([s3dis.PALETTE[c] for c in s3dis.CLASSES] + [(0, 0, 0)], dtype=np.uint8)
    for name, panos in stanford2d3ds.list_panoramas(pano_dir, scenes).items():
        if name not in clouds.scenes:
            tqdm.write(f"no 3D semantics for {name}, panoramas skipped")
            continue
        out_dir = os.path.join(area_dir, name, "panorama", proposals)
        os.makedirs(out_dir, exist_ok=True)
        for pano in tqdm(panos, desc=f"panoramas {name}", leave=False):
            depth = cv2.imread(pano.depth, -1) / stanford2d3ds.DEPTH_SCALE
            depth[depth == 65535 / stanford2d3ds.DEPTH_SCALE] = 0
            pose = stanford2d3ds.panorama_frame_pose(pano.pose)
            if alignment is not None:
                pose = np.dot(alignment, pose)
            labels = propagate(depth, pose, clouds, name, depth_correspondence)
            cv2.imwrite(os.path.join(out_dir, pano.camera + ".png"), labels)
            if save_color:
                cv2.imwrite(os.path.join(out_dir, pano.camera + "_color.jpg"),
                            palette[np.minimum(labels, len(palette) - 1)][..., ::-1])
