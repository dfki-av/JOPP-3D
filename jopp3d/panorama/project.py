"""3D-to-panorama semantic propagation.

Every pixel of a panorama's depth map is lifted to world coordinates and takes
the label of its nearest semantic 3D point.

Depth correspondence: a panorama often sees past its own room, e.g. through
doors into corridors. So the labels are looked up in the clouds of every scene
whose oriented bounding box contains any of the panorama's points, not only in
the panorama's own scene. Merging those clouds into one KD-tree replaces
pairwise depth comparisons between adjacent panoramas.
"""
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

INVALID = 255


def unproject(depth, cam_to_world):
    """(H*W, 3) world points of an equirectangular depth map (metres)."""
    H, W = depth.shape
    theta = (np.arange(W) / W) * 2 * np.pi
    phi = (np.arange(H) / H) * np.pi
    theta, phi = np.meshgrid(theta, phi)
    x = depth * np.sin(phi) * np.cos(theta)
    y = depth * np.cos(phi)
    z = depth * np.sin(phi) * np.sin(theta)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.stack((x, y, z), axis=-1).reshape(-1, 3)))
    cloud.transform(cam_to_world)
    return cloud


class SemanticClouds:
    """Labelled scene clouds of one area, with their oriented bounding boxes."""

    def __init__(self):
        self.scenes, self.points, self.labels, self.boxes = [], [], [], []

    def add(self, scene, points, labels):
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        self.scenes.append(scene)
        self.points.append(points)
        self.labels.append(np.asarray(labels))
        self.boxes.append(cloud.get_oriented_bounding_box())

    def overlapping(self, cloud):
        """Indices of the scenes whose bounding box contains at least one point of ``cloud``."""
        return [i for i, box in enumerate(self.boxes) if len(box.get_point_indices_within_bounding_box(cloud.points))]


def propagate(depth, cam_to_world, clouds, scene=None, depth_correspondence=True):
    """(H, W) uint8 labels of a panorama; ``INVALID`` where depth is missing.

    Args:
        depth: (H, W) metres, 0 where invalid.
        clouds: SemanticClouds of the panorama's area.
        scene: the panorama's own scene; only it is used without depth correspondence.
    """
    cloud = unproject(depth, cam_to_world)
    chosen = clouds.overlapping(cloud) if depth_correspondence else [clouds.scenes.index(scene)]
    out = np.full(depth.size, INVALID, dtype=np.uint8)
    valid = depth.reshape(-1) > 0
    if chosen and valid.any():
        tree = cKDTree(np.concatenate([clouds.points[i] for i in chosen]))
        labels = np.concatenate([clouds.labels[i] for i in chosen])
        _, nearest = tree.query(np.asarray(cloud.points)[valid], k=1, workers=-1)
        out[valid] = labels[nearest]
    return out.reshape(depth.shape)
