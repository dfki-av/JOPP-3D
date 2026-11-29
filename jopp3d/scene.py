"""File layout of a processed scene.

::

    <scene_dir>/
        pointcloud.ply                  dataset point cloud (S3DIS room, all points)
        pointcloud_reconstructed.ply    cloud rebuilt from the tangent views
        tangent/                        tangent views, see jopp3d.tangent.scene
        proposals/<name>.npz            class-agnostic 3D instance proposals
        features/<name>.npy             JOPP-3D embedding per proposal
        semantics/<name>.npy            per-point class indices
        semantics/<name>.ply            the same, coloured

``<name>`` identifies a proposal set, e.g. ``mask3d_release`` (Mask3D's released
S3DIS predictions on the dataset cloud) or ``mask3d_reconstructed``.
"""
import os

POINTCLOUDS = {"dataset": "pointcloud.ply", "reconstructed": "pointcloud_reconstructed.ply"}


def pointcloud_path(scene_dir, which="dataset"):
    return os.path.join(scene_dir, POINTCLOUDS[which])


def proposals_path(scene_dir, name):
    return os.path.join(scene_dir, "proposals", name + ".npz")


def features_path(scene_dir, name):
    return os.path.join(scene_dir, "features", name + ".npy")


def semantics_path(scene_dir, name, ext=".npy"):
    return os.path.join(scene_dir, "semantics", name + ext)


def list_scenes(area_dir):
    return sorted(d for d in os.listdir(area_dir) if os.path.isdir(os.path.join(area_dir, d)))
