"""Icosahedron geometry behind the tangential decomposition.

Each of the 20 faces of a regular icosahedron defines one tangent (perspective)
view. ``face_poses`` turns every face barycenter into a rotation-only camera pose
whose optical axis points at that face.

Face order follows the bundled icosphere export: faces 0-4 form the top cap,
10-14 the bottom cap, and 5-9 and 15-19 the two middle rings.
"""
import os

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

_ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

NUM_FACES = 20
TOP_CAP = tuple(range(0, 5))
BOTTOM_CAP = tuple(range(10, 15))
MIDDLE_RINGS = tuple(range(5, 10)) + tuple(range(15, 20))

# Which faces feed the semantic alignment. All 20 faces are always written; the
# default, "middle", aligns on the two middle rings.
FACE_SETS = {
    "all": tuple(range(NUM_FACES)),
    "middle": MIDDLE_RINGS,
    "no_bottom": tuple(i for i in range(NUM_FACES) if i not in BOTTOM_CAP),
}


def load_icosphere():
    """Return face vertices (20, 3, 3) and face barycenters (20, 3), float32."""
    vertices = np.load(os.path.join(_ASSETS, "icosphere_face_vertices.npy"))
    barycenters = np.load(os.path.join(_ASSETS, "icosphere_barycenters.npy"))
    return vertices, barycenters


def _rodrigues_between(init, target):
    """Rotation taking direction ``init`` onto direction ``target``."""
    theta = np.arccos(np.dot(target, init) / (np.linalg.norm(target) * np.linalg.norm(init)))
    cross = np.cross(init, target)
    cross_norm = np.linalg.norm(cross)
    axis_angle = theta * cross / cross_norm
    R, _ = cv2.Rodrigues(axis_angle)
    return R


def _align_azimuth(R1, axis, barycenter):
    """Second rotation: swing the rotated ``axis`` around y onto the barycenter azimuth."""
    init = np.dot(R1, axis[:, None]).squeeze()
    init[1] = 0
    target = barycenter.copy()
    target[1] = 0
    return _rodrigues_between(init, target)


def face_poses():
    """4x4 camera pose (rotation only) of each of the 20 tangent views.

    The poses live in the panorama camera frame; multiply by a panorama's
    camera-to-world pose to get the tangent view's camera-to-world pose.
    """
    vertices, barycenters = load_icosphere()
    poses = []
    for i in range(NUM_FACES):
        xyz = barycenters[i, :]
        r = np.linalg.norm(xyz)
        if i in TOP_CAP:
            # point the image's up-direction at the face vertex nearest the pole
            target = np.asarray(vertices[i, np.argmax(np.asarray(vertices[i, :, 1])), :])
            d = np.linalg.norm(target - xyz)
            R1 = _rodrigues_between(np.array([0, -d, r]), target)
            R2 = _align_azimuth(R1, np.array([0, 0, 1]), xyz)
        elif i in BOTTOM_CAP:
            target = np.asarray(vertices[i, np.argmin(np.asarray(vertices[i, :, 1])), :])
            d = np.linalg.norm(target - xyz)
            R1 = _rodrigues_between(np.array([0, d, r]), target)
            R2 = _align_azimuth(R1, np.array([0, 0, r]), xyz)
        else:
            y = xyz[1]
            z = np.sqrt(r ** 2 - y ** 2)
            target = np.array([0, y, -z])
            R1 = _rodrigues_between(np.array([0, 0, r]), target)
            R2 = _align_azimuth(R1, np.array([0, 0, r]), xyz)
        R = np.dot(R2, R1)

        Ry = Rotation.from_euler("y", 90, degrees=True)
        Rz = Rotation.from_euler("z", 180, degrees=True)
        rot = np.dot(np.dot(Rz.as_matrix(), Ry.as_matrix()), R)
        pose = np.vstack([np.hstack([rot, np.array([0, 0, 0])[:, None]]), np.array([0, 0, 0, 1])])
        poses.append(pose)
    return np.stack(poses)
