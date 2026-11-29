"""S3DIS room point clouds (Stanford3dDataset_v1.2_Aligned).

The point clouds distributed with S3DIS are used at full resolution:
``Area_5/<room>/<room>.txt`` holds one ``x y z r g b`` row per point. The
precomputed instance proposals index these points in file order.
"""
import os

import numpy as np
import open3d as o3d

CLASSES = ("beam", "board", "bookcase", "ceiling", "chair", "clutter", "column",
           "door", "floor", "sofa", "table", "wall", "window")
# Label for points that no query claims
RESIDUAL_CLASS = "clutter"
PALETTE = {
    "beam": (255, 255, 0), "board": (200, 200, 200), "bookcase": (10, 200, 100),
    "ceiling": (0, 255, 0), "chair": (255, 0, 0), "clutter": (50, 50, 50),
    "column": (0, 255, 255), "door": (200, 200, 100), "floor": (0, 0, 255),
    "sofa": (200, 100, 100), "table": (170, 120, 200), "wall": (100, 100, 255),
    "window": (255, 0, 255),
}


def room_txt(s3dis_root, area, room):
    """Path of a room's point cloud txt. ``area`` may be 'area_5a', 'area_5b' or 'Area_5'."""
    number = area.split("_")[1].rstrip("ab")
    return os.path.join(s3dis_root, f"Area_{number}", room, f"{room}.txt")


def txt_to_pointcloud(txt_path):
    """Load a room txt as a colored Open3D point cloud, keeping every point in file order."""
    import pandas as pd
    data = pd.read_csv(txt_path, sep=r"\s+", header=None, float_precision="round_trip").to_numpy(dtype=np.float64)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(data[:, :3])
    cloud.colors = o3d.utility.Vector3dVector(data[:, 3:6] / 255)
    return cloud
