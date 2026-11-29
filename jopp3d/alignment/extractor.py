"""JOPP-3D semantic alignment: one CLIP embedding per 3D proposal.

Adapted from OpenMask3D's FeaturesExtractor (https://github.com/OpenMask3D/openmask3d,
MIT License). For every proposal:

1. take the K tangent views in which it covers the most pixels;
2. prompt SAM with its projected pixels to get a 2D instance mask;
3. crop the view around the mask at ``num_levels`` box sizes and, unlike
   OpenMask3D, zero out every pixel outside the SAM mask (``use_sam_mask=False``
   keeps the plain crops);
4. average the L2-normalized CLIP embeddings of all crops.
"""
import os

import clip
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .sam import CachedSam, best_sam_mask, initialize_sam, mask_box


class FeatureExtractor:
    def __init__(self, sam_checkpoint, sam_model_type="vit_h", clip_model="ViT-L/14@336px", device="cuda"):
        self.device = device
        self.sam = initialize_sam(device, sam_model_type, sam_checkpoint)
        self.clip, self.preprocess = clip.load(clip_model, device)
        self.dim = self.clip.visual.output_dim

    def extract(self, views, visibility, top_k=5, num_levels=3, expansion_ratio=0.1,
                num_random_rounds=10, num_selected_points=5, use_sam_mask=True, seed=0,
                cache_embeddings=True, crops_dir=None):
        """(num_masks, dim) float32 embeddings; all-zero rows for proposals never seen."""
        rng = np.random.RandomState(seed)
        sam = CachedSam(self.sam, enabled=cache_embeddings)
        images = [np.asarray(im) for im in views.images]
        top = visibility.top_views(top_k)
        features = np.zeros((visibility.num_masks, self.dim), dtype=np.float32)
        if crops_dir:
            os.makedirs(crops_dir, exist_ok=True)

        for k, mask in enumerate(tqdm(visibility.kept, desc="alignment", leave=False)):
            crops = []
            for view in top[k]:
                coords = visibility.pixel_coords(view, k)
                if coords.shape[0] == 0:
                    continue
                sam.set_image(view, images[view])
                sam_mask = best_sam_mask(images[view], coords, self.sam, rng, num_random_rounds, num_selected_points)
                if not sam_mask.any():
                    continue
                for level in range(num_levels):
                    box = mask_box(sam_mask, level, expansion_ratio)
                    if use_sam_mask:
                        crop = Image.fromarray(images[view] * sam_mask[:, :, None]).crop(box)
                    else:
                        crop = views.images[view].crop(box)
                    if crops_dir:
                        crop.save(os.path.join(crops_dir, f"crop{mask}_{view}_{level}.png"))
                    crops.append(self.preprocess(crop))
            if crops:
                with torch.no_grad():
                    emb = self.clip.encode_image(torch.stack(crops).to(self.device)).float()
                    emb /= emb.norm(dim=-1, keepdim=True)
                features[mask] = emb.mean(axis=0).cpu().numpy()
        return features
