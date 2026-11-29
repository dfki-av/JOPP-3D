"""Tangential decomposition of an equirectangular RGB-D panorama.

Every icosahedron face becomes a ``width x height`` pinhole view with horizontal
field of view ``fov_deg`` (100 degrees by default). Each tangent pixel's ray is
mapped to its equirectangular position. RGB is sampled bilinearly and depth with
nearest neighbour, and the panorama's ray depth is converted to z-depth.
"""
from dataclasses import dataclass

import numpy as np
import open3d as o3d
from scipy.ndimage import map_coordinates


@dataclass
class TangentSpec:
    width: int = 640
    height: int = 480
    fov_deg: float = 100.0      # horizontal FoV of each tangent view
    depth_scale: float = 512.0  # PNG depth units per metre, for input and output
    max_depth: float = 10.0     # panorama depth beyond this (metres) counts as invalid


def tangent_intrinsics(spec):
    """Pinhole intrinsics shared by all tangent views: f = (W/2) / tan(FoV_h/2)."""
    f = 0.5 * spec.width / np.tan(spec.fov_deg / 180 * np.pi / 2)
    cx, cy = int(spec.width / 2), int(spec.height / 2)
    return np.array([[f, 0, cx],
                     [0, f, cy],
                     [0, 0, 1]])


def _sampling_grid(spec, K, face_pose, equi_h, equi_w):
    """Equirectangular sample position (u, v) of every tangent pixel."""
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    R_y = o3d.geometry.PointCloud().get_rotation_matrix_from_axis_angle((0, np.pi, 0))

    i, j = np.meshgrid(np.arange(spec.width), np.arange(spec.height))
    x = (i - cx) / fx
    y = (j - cy) / fy
    z = np.ones_like(x)
    dirs = np.stack([x, y, z], axis=-1)
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
    dirs_world = (R_y @ face_pose[:3, :3] @ dirs.reshape(-1, 3).T).T.reshape(spec.height, spec.width, 3)

    theta = np.arctan2(dirs_world[..., 0], dirs_world[..., 2])  # longitude
    phi = np.arcsin(dirs_world[..., 1])                         # latitude
    u = (theta / np.pi + 1.0) / 2.0 * equi_w
    v = (phi / (0.5 * np.pi) + 1.0) / 2.0 * equi_h
    return u, v, R_y, dirs_world


def _ray_to_z_depth(ray_depth, R_y, face_pose, dirs_world):
    """Scale ray depth by the cosine to the view's optical axis."""
    axis = (R_y @ face_pose[:3, :3] @ np.array([0, 0, 1])[:, None]).squeeze()
    cam_direction = axis[None, None, :].repeat(dirs_world.shape[0], axis=0).repeat(dirs_world.shape[1], axis=1)
    dot_product = np.sum(dirs_world * cam_direction, axis=-1)
    norm_dirs = np.linalg.norm(dirs_world, axis=-1)
    norm_cam = np.linalg.norm(cam_direction, axis=-1)
    cos_theta = dot_product / (norm_dirs * norm_cam)
    return ray_depth * cos_theta


def decompose_panorama(rgb, depth, face_poses, spec=None, invalid_mask=None):
    """Sample the tangent views of one panorama.

    Args:
        rgb: (H, W, 3) uint8 panorama. The channel order is kept as given.
        depth: (H, W) float ray depth in metres.
        face_poses: (F, 4, 4) tangent camera poses in the panorama frame,
            usually ``icosphere.face_poses()``.
        spec: TangentSpec.
        invalid_mask: optional (H, W) bool, True where depth must be ignored
            (e.g. the black capture borders of Stanford-2D-3D-S).

    Returns:
        views: list of (rgb_view uint8 (h, w, 3), depth_view uint16 (h, w)),
            one per face pose, with depth in ``spec.depth_scale`` units of z-depth.
        K: (3, 3) intrinsics of the tangent views.
    """
    spec = spec or TangentSpec()
    depth = np.array(depth, dtype=np.float64)
    if invalid_mask is not None:
        depth[invalid_mask] = 0
    depth[depth > spec.max_depth] = 0

    K = tangent_intrinsics(spec)
    equi_h, equi_w = rgb.shape[:2]
    views = []
    for face_pose in face_poses:
        u, v, R_y, dirs_world = _sampling_grid(spec, K, face_pose, equi_h, equi_w)
        coords = [v.ravel(), u.ravel()]
        rgb_view = np.stack(
            [map_coordinates(rgb[..., c], coords, order=1, mode="wrap").reshape(spec.height, spec.width)
             for c in range(3)], axis=-1)
        depth_view = map_coordinates(depth, coords, order=0, mode="wrap").reshape(spec.height, spec.width)
        z_depth = _ray_to_z_depth(depth_view, R_y, face_pose, dirs_world)
        views.append((rgb_view, (spec.depth_scale * z_depth).astype(np.uint16)))
    return views, K
