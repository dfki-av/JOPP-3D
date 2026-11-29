"""Stanford-2D-3D-S panoramas: file discovery, camera poses and capture masks.

Expected layout of one area (as distributed by Stanford-2D-3D-S)::

    <area>/pano/rgb/camera_<hash>_<room>_<n>_frame_equirectangular_domain_rgb.png
    <area>/pano/depth/..._depth.png      # uint16, 1/512 m, 65535 = invalid
    <area>/pano/pose/..._pose.json
    <area>/pano/semantic/..._semantic.png

Area 5 is split into area_5a and area_5b. Area 5b panoramas are moved into the
coordinate frame of the S3DIS point clouds with the bundled
``assets/area_5b_to_s3dis.txt``.
"""
import glob
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np
import open3d as o3d

_ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
_NAME = re.compile(r"^camera_(?P<camera>[0-9a-f]+)_(?P<scene>[A-Za-z]+_\d+)_frame_equirectangular_domain_rgb\.png$")

DEPTH_SCALE = 512.0  # PNG units per metre


@dataclass
class Panorama:
    camera: str
    scene: str
    rgb: str
    depth: str
    pose: str
    semantic: Optional[str] = None


def list_panoramas(pano_dir, scenes=None) -> Dict[str, List[Panorama]]:
    """Group an area's panoramas by scene, cameras sorted by hash."""
    by_scene = defaultdict(list)
    for rgb in glob.glob(os.path.join(pano_dir, "rgb", "*.png")):
        match = _NAME.match(os.path.basename(rgb))
        if match is None:
            continue
        camera, scene = match["camera"], match["scene"]
        if scenes and scene not in scenes:
            continue
        stem = os.path.basename(rgb)[: -len("_rgb.png")]
        semantic = os.path.join(pano_dir, "semantic", stem + "_semantic.png")
        by_scene[scene].append(Panorama(
            camera=camera, scene=scene, rgb=rgb,
            depth=os.path.join(pano_dir, "depth", stem + "_depth.png"),
            pose=os.path.join(pano_dir, "pose", stem + "_pose.json"),
            semantic=semantic if os.path.exists(semantic) else None))
    return {scene: sorted(panos, key=lambda p: p.camera) for scene, panos in sorted(by_scene.items())}


def read_depth(path, depth_scale=DEPTH_SCALE):
    """Ray depth in metres (float64)."""
    return cv2.imread(path, -1).astype(np.float64) / depth_scale


def tangent_frame_pose(pose_path):
    """Camera-to-world pose of a panorama in the frame used for tangent views."""
    with open(pose_path) as f:
        pose = json.load(f)
    rot = pose["final_camera_rotation"]
    pcd = o3d.geometry.PointCloud()
    roll = pcd.get_rotation_matrix_from_xyz([-rot[0], 0, 0])
    pitch = pcd.get_rotation_matrix_from_xyz([0, rot[1], 0])
    yaw = pcd.get_rotation_matrix_from_xyz([0, 0, np.pi + rot[2]])
    rotation = np.dot(yaw, np.dot(pitch, roll))
    location = np.array(pose["camera_location"])
    return np.concatenate([np.concatenate([rotation, location[:, None]], axis=1),
                           np.array([0, 0, 0, 1])[None, :]], axis=0)


def panorama_frame_pose(pose_path):
    """Camera-to-world pose of a panorama in the frame of its equirectangular pixels.

    This is the convention ``jopp3d.panorama.unproject`` expects. It differs
    from ``tangent_frame_pose``, which is in the frame of the tangent views.
    """
    with open(pose_path) as f:
        pose = json.load(f)
    rot = pose["final_camera_rotation"]
    pcd = o3d.geometry.PointCloud()
    roll = pcd.get_rotation_matrix_from_xyz([rot[0], 0, 0])
    pitch = pcd.get_rotation_matrix_from_xyz([0, rot[1], 0])
    yaw = pcd.get_rotation_matrix_from_xyz([0, 0, -np.pi / 2 + rot[2]])
    rotation = np.dot(yaw, np.dot(pitch, roll))
    location = np.array(pose["camera_location"])
    return np.concatenate([np.concatenate([rotation, location[:, None]], axis=1),
                           np.array([0, 0, 0, 1])[None, :]], axis=0)


UNLABELED = 255
_MISSING_COLOR = 0x0D0D0D  # pixels without a semantic label in Stanford-2D-3D-S


def instance_class_table(semantic_labels_path, classes):
    """Class index for every entry of Stanford-2D-3D-S ``semantic_labels.json``.

    Entries look like ``chair_3_office_20_5``; ``<UNK>`` entries and classes
    outside ``classes`` map to ``UNLABELED``.
    """
    with open(semantic_labels_path) as f:
        names = json.load(f)
    table = np.full(len(names), UNLABELED, dtype=np.uint8)
    for k, name in enumerate(names):
        cls = name.split("_")[0]
        if cls in classes:
            table[k] = classes.index(cls)
    return table


def read_semantic_gt(path, class_table):
    """(H, W) uint8 class indices of a semantic panorama; ``UNLABELED`` where unknown."""
    bgr = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.int64)
    index = bgr[..., 2] * 65536 + bgr[..., 1] * 256 + bgr[..., 0]
    labels = np.full(index.shape, UNLABELED, dtype=np.uint8)
    ok = (index != _MISSING_COLOR) & (index < len(class_table))
    labels[ok] = class_table[index[ok]]
    return labels


def area_alignment(area) -> Optional[np.ndarray]:
    """4x4 transform from an area's panorama frame to the S3DIS frame, if one is needed."""
    if area == "area_5b":
        return np.loadtxt(os.path.join(_ASSETS, "area_5b_to_s3dis.txt"))
    return None


def black_border_mask(bgr, threshold=10):
    """True on the black, unobserved border of a Stanford-2D-3D-S panorama.

    ``bgr`` is the panorama as loaded by ``cv2.imread``. The largest non-black
    region is taken as the valid capture area and eroded by 2 px; everything
    outside it is marked invalid.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, black = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(255 - black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = np.zeros_like(gray, dtype=np.uint8)
    cv2.drawContours(valid, [max(contours, key=cv2.contourArea)], -1, 1, thickness=cv2.FILLED)
    valid = cv2.erode(valid, np.ones((3, 3), np.uint8), iterations=2)
    return valid == 0
