"""Storage of class-agnostic 3D instance proposals.

A proposal set is a boolean matrix ``masks[num_points, num_masks]``: column j
selects the points of proposal j. Proposals may overlap.

``.npz`` files hold the matrix bit-packed along the point axis. OpenMask3D-style
``.pt`` files, a dense (num_points, num_masks) float array, are read as well.
"""
import numpy as np


def save_masks(path, masks):
    masks = np.asarray(masks, dtype=bool)
    np.savez_compressed(path, packed=np.packbits(masks, axis=0),
                        num_points=masks.shape[0], num_masks=masks.shape[1])


def load_masks(path):
    """(num_points, num_masks) bool array."""
    if str(path).endswith(".npz"):
        data = np.load(path)
        masks = np.unpackbits(data["packed"], axis=0, count=int(data["num_points"])).astype(bool)
        assert masks.shape[1] == int(data["num_masks"])
        return masks
    import torch  # legacy dense format
    masks = torch.load(path)
    return np.asarray(masks) > 0
