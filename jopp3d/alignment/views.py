"""The tangent views a scene's semantic alignment runs on."""
import os

import cv2
import numpy as np
from PIL import Image

from jopp3d.tangent.scene import read_view_names


class TangentViews:
    """RGB, depth, intrinsics and poses of the alignment views listed in views.txt."""

    def __init__(self, scene_dir, depth_scale=512.0, names=None):
        self.root = os.path.join(scene_dir, "tangent")
        self.names = names or read_view_names(scene_dir, "align")
        self.depth_scale = depth_scale
        self.intrinsic = np.loadtxt(os.path.join(self.root, "intrinsics.txt"))[:3, :3]
        self.images = [Image.open(os.path.join(self.root, "rgb", n + ".png")).convert("RGB") for n in self.names]

    def __len__(self):
        return len(self.names)

    def world_to_camera(self, i):
        """(3, 4) extrinsics of view i."""
        return np.linalg.inv(np.loadtxt(os.path.join(self.root, "pose", self.names[i] + ".txt")))[:3, :]

    def depth(self, i):
        """(h, w) z-depth of view i in metres; 0 where invalid."""
        return cv2.imread(os.path.join(self.root, "depth", self.names[i] + ".png"), -1) / self.depth_scale
