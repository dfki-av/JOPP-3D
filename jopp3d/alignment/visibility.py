"""Where each 3D proposal is visible in the tangent views.

Adapted from OpenMask3D's PointProjector (https://github.com/OpenMask3D/openmask3d,
MIT License). Points are projected into every view and kept where their depth
agrees with the view's depth map within ``vis_threshold``. For every
(view, proposal) pair this stores the set of image pixels the proposal's
visible points land on. OpenMask3D keeps a dense (views x proposals x h x w)
array for this. A sparse per-pair pixel list gives the same pixels, counts
and top-K views while needing far less memory on large scenes.
"""
import numpy as np
from tqdm import tqdm


class ProposalVisibility:
    def __init__(self, points, masks, views, vis_threshold=0.2, min_mask_points=0):
        """
        Args:
            points: (N, 3) scene points.
            masks: (N, M) bool proposals.
            views: TangentViews.
            vis_threshold: max |view depth - point depth| in metres for a point to count as visible.
            min_mask_points: proposals with this many points or fewer get no embedding.
        """
        self.num_masks = masks.shape[1]
        self.kept = np.flatnonzero(masks.sum(axis=0) > min_mask_points)
        K = views.intrinsic
        X = np.append(points, np.ones((points.shape[0], 1)), axis=-1)
        self.height, self.width = views.depth(0).shape
        self.pixels = []
        self.counts = np.zeros((len(views), len(self.kept)), dtype=int)
        kept_masks = masks[:, self.kept]
        for i in tqdm(range(len(views)), desc="visibility", leave=False):
            projected = (K @ views.world_to_camera(i) @ X.T).T
            uv = np.zeros((points.shape[0], 2), dtype=int)
            front = projected[:, 2] != 0
            uv[front] = np.stack([projected[:, 0][front] / projected[:, 2][front],
                                  projected[:, 1][front] / projected[:, 2][front]], axis=1)
            visible = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < self.width) & (uv[:, 1] < self.height)
            depth = views.depth(i)
            visible[visible] = np.abs(depth[uv[visible, 1], uv[visible, 0]] - projected[visible, 2]) <= vis_threshold

            idx = np.flatnonzero(visible)
            linear = uv[idx, 1] * self.width + uv[idx, 0]
            in_mask = kept_masks[idx]
            view_pixels = []
            for j in range(len(self.kept)):
                pix = np.unique(linear[in_mask[:, j]])
                view_pixels.append(pix)
                self.counts[i, j] = pix.size
            self.pixels.append(view_pixels)

    def top_views(self, k):
        """(len(kept), k) indices of the k views where each kept proposal covers most pixels."""
        return np.argsort(-self.counts, axis=0)[:k, :].T

    def pixel_coords(self, view, kept_index):
        """(n, 2) (row, col) pixels of a kept proposal in a view, in row-major order."""
        pix = self.pixels[view][kept_index]
        return np.stack([pix // self.width, pix % self.width], axis=1)
