"""Scene point cloud reconstruction from tangent views.

Every tangent RGB-D view is back-projected and moved to world coordinates with
its pose. The union over all faces and panoramas of a scene is then voxelized.
"""
import numpy as np
import open3d as o3d


def backproject_view(rgb, depth, K, pose, depth_scale=512.0, max_depth=10.0):
    """Colored world-frame point cloud of one tangent view.

    Args:
        rgb: (h, w, 3) uint8 in RGB order.
        depth: (h, w) uint16 z-depth in ``depth_scale`` units.
        K: (3, 3) intrinsics.
        pose: (4, 4) camera-to-world pose of the view.
    """
    h, w = depth.shape
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(np.ascontiguousarray(rgb)),
        o3d.geometry.Image(depth.astype(np.float32)),
        depth_scale=depth_scale, depth_trunc=max_depth, convert_rgb_to_intensity=False)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    return o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsic).transform(pose)


def reconstruct_scene(views, K, voxel_size=0.02, depth_scale=512.0, max_depth=10.0):
    """Voxelized union of back-projected tangent views.

    Args:
        views: iterable of (rgb, depth, pose) tuples, as taken by ``backproject_view``.
        voxel_size: voxel edge in metres.
    """
    cloud = o3d.geometry.PointCloud()
    for rgb, depth, pose in views:
        cloud += backproject_view(rgb, depth, K, pose, depth_scale, max_depth)
    return cloud.voxel_down_sample(voxel_size)
