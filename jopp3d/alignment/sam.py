"""SAM prompting and crop boxes for the alignment stage.

Adapted from OpenMask3D (https://github.com/OpenMask3D/openmask3d, MIT License).
The only change is that prompt points are drawn from an explicit random state,
so feature extraction is reproducible.
"""
import numpy as np
import torch
from segment_anything import SamPredictor, sam_model_registry


def initialize_sam(device, model_type, checkpoint):
    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    sam.to(device)
    return SamPredictor(sam)


class CachedSam:
    """A SamPredictor that remembers each view's image embedding.

    The alignment visits the same view once per proposal. Restoring the cached
    embedding instead of re-encoding the view gives identical masks, much faster.
    """

    def __init__(self, predictor, enabled=True):
        self.predictor = predictor
        self.enabled = enabled
        self._cache = {}

    def set_image(self, key, image):
        p = self.predictor
        if self.enabled and key in self._cache:
            p.features, p.original_size, p.input_size = self._cache[key]
            p.is_image_set = True
            return
        p.set_image(image)
        if self.enabled:
            self._cache[key] = (p.features, p.original_size, p.input_size)


def best_sam_mask(image, point_coords, predictor, rng, num_random_rounds=10, num_selected_points=5):
    """Highest-scoring SAM mask over random subsets of the projected points.

    Args:
        image: (h, w, 3) image already set on the predictor (only its shape is used here).
        point_coords: (n, 2) (row, col) pixels of the proposal in this view.
        rng: np.random.RandomState used to shuffle the prompt points.
    """
    best_score = 0
    best_mask = np.zeros(image.shape[:2], dtype=bool)
    coords = point_coords[:, ::-1].copy()  # SAM expects (x, y)
    for _ in range(num_random_rounds):
        rng.shuffle(coords)
        masks, scores, _ = predictor.predict(
            point_coords=coords[:num_selected_points],
            point_labels=np.ones(coords[:num_selected_points].shape[0]),
            multimask_output=False)
        if scores[0] > best_score:
            best_score = scores[0]
            best_mask = masks[0]
    return best_mask


def mask_box(mask, level=0, expansion_ratio=0.1):
    """(x1, y1, x2, y2) box of a mask, grown by ``expansion_ratio * level`` per side."""
    mask = torch.as_tensor(mask)
    cols = torch.nonzero(mask.sum(axis=0))[:, 0]
    rows = torch.nonzero(mask.sum(axis=1))[:, 0]
    x1, x2 = cols.min().item(), cols.max().item() + 1
    y1, y2 = rows.min().item(), rows.max().item() + 1
    if level == 0:
        return x1, y1, x2, y2
    x_exp = int(abs(x2 - x1) * expansion_ratio) * level
    y_exp = int(abs(y2 - y1) * expansion_ratio) * level
    h, w = mask.shape
    return max(0, x1 - x_exp), max(0, y1 - y_exp), min(w, x2 + x_exp), min(h, y2 + y_exp)
