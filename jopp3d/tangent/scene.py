"""On-disk tangent views of a scene.

Layout written by ``decompose_scene``::

    <scene_dir>/tangent/rgb/<camera>_<face>.png    all 20 faces of every panorama
    <scene_dir>/tangent/depth/<camera>_<face>.png  uint16 z-depth, 1/depth_scale m
    <scene_dir>/tangent/pose/<camera>_<face>.txt   4x4 camera-to-world pose
    <scene_dir>/tangent/intrinsics.txt             3x3, shared by all views
    <scene_dir>/tangent/views.txt                  views used for alignment, in order

Views in ``views.txt`` are ordered by camera hash, then face index.
"""
import os
from dataclasses import dataclass
from typing import Iterable, List, Optional

import cv2
import numpy as np

from .decompose import TangentSpec, decompose_panorama
from .icosphere import FACE_SETS, NUM_FACES, face_poses
from .reconstruct import reconstruct_scene


@dataclass
class PanoramaInput:
    camera: str
    bgr: np.ndarray                  # (H, W, 3) uint8, as loaded by cv2
    depth: np.ndarray                # (H, W) float ray depth in metres
    cam_to_world: np.ndarray         # (4, 4)
    invalid_mask: Optional[np.ndarray] = None


def view_name(camera, face):
    return f"{camera}_{face:02d}"


def decompose_scene(panoramas: Iterable[PanoramaInput], scene_dir, spec=None, faces="middle",
                    alignment=None) -> List[str]:
    """Write the tangent views of all panoramas of one scene.

    Args:
        faces: key of ``FACE_SETS`` selecting the views listed in views.txt.
        alignment: optional 4x4 transform applied after each view's pose,
            e.g. ``stanford2d3ds.area_alignment('area_5b')``.

    Returns:
        names of the alignment views, in order.
    """
    spec = spec or TangentSpec()
    root = os.path.join(scene_dir, "tangent")
    for sub in ("rgb", "depth", "pose"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)

    poses = face_poses()
    cameras = []
    K = None
    for pano in panoramas:
        views, K = decompose_panorama(pano.bgr, pano.depth, poses, spec, pano.invalid_mask)
        for face, (rgb_view, depth_view) in enumerate(views):
            name = view_name(pano.camera, face)
            pose = np.dot(pano.cam_to_world, poses[face])
            if alignment is not None:
                pose = np.dot(alignment, pose)
            cv2.imwrite(os.path.join(root, "rgb", name + ".png"), rgb_view)
            cv2.imwrite(os.path.join(root, "depth", name + ".png"), depth_view)
            np.savetxt(os.path.join(root, "pose", name + ".txt"), pose)
        cameras.append(pano.camera)
    if K is None:
        raise ValueError(f"no panoramas given for {scene_dir}")

    np.savetxt(os.path.join(root, "intrinsics.txt"), K)
    names = [view_name(c, f) for c in sorted(cameras) for f in FACE_SETS[faces]]
    with open(os.path.join(root, "views.txt"), "w") as f:
        f.write("\n".join(names) + "\n")
    return names


def read_view_names(scene_dir, which="align"):
    """Alignment views (``which='align'``) or every written view (``'all'``)."""
    root = os.path.join(scene_dir, "tangent")
    if which == "align":
        with open(os.path.join(root, "views.txt")) as f:
            return [line.strip() for line in f if line.strip()]
    names = sorted(n[:-4] for n in os.listdir(os.path.join(root, "rgb")) if n.endswith(".png"))
    return names


def load_view(scene_dir, name):
    """(rgb uint8 RGB order, depth uint16, pose 4x4) of one tangent view."""
    root = os.path.join(scene_dir, "tangent")
    bgr = cv2.imread(os.path.join(root, "rgb", name + ".png"))
    depth = cv2.imread(os.path.join(root, "depth", name + ".png"), -1)
    pose = np.loadtxt(os.path.join(root, "pose", name + ".txt"))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth, pose


def reconstruct_scene_from_views(scene_dir, voxel_size=0.02, spec=None):
    """Reconstruct a scene cloud from all of its tangent views (every face, every panorama)."""
    spec = spec or TangentSpec()
    K = np.loadtxt(os.path.join(scene_dir, "tangent", "intrinsics.txt"))
    names = read_view_names(scene_dir, which="all")
    if len(names) % NUM_FACES:
        raise ValueError(f"{scene_dir}: expected {NUM_FACES} views per panorama, found {len(names)}")
    views = (load_view(scene_dir, n) for n in names)
    return reconstruct_scene(views, K, voxel_size, spec.depth_scale, spec.max_depth)
