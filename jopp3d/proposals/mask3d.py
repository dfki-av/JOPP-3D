"""Class-agnostic 3D instance proposals from Mask3D, run from scratch.

Mask3D runs on a scene's point cloud, e.g. the one reconstructed from the
tangent views, instead of using the released S3DIS predictions
(``mask3d_release``).

The model code lives in ``third_party/mask3d``. It is Mask3D as packaged by
OpenMask3D for class-agnostic masks, with the JOPP-3D post-processing:
proposals are ranked by size, proposals under 100 points are dropped, and
proposals overlapping by IoU > 0.6 are merged. It runs in a subprocess because
it is configured through Hydra.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

from .masks import save_masks

MASK3D_DIR = os.environ.get(
    "JOPP3D_MASK3D_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "mask3d"))


def run_mask3d(ply_path, checkpoint, out_path, num_queries=100, num_labels=13, work_dir=None, seed=0):
    """Run Mask3D on a coloured point cloud and save its proposals to ``out_path`` (.npz).

    Args:
        checkpoint: Mask3D checkpoint, e.g. the S3DIS Area-5 model ``area5_scannet_pretrained.ckpt``.
        num_labels: classes the checkpoint predicts (13 for S3DIS). The backbone has this many
            outputs and the class head one more (no-object).
    Returns:
        (num_points, num_proposals) bool masks, aligned with the points of ``ply_path``.
    """
    import torch

    ply_path, checkpoint = os.path.abspath(ply_path), os.path.abspath(checkpoint)
    work_dir = os.path.abspath(work_dir or tempfile.mkdtemp(prefix="mask3d_"))
    cmd = [sys.executable, "get_masks_single_scene.py",
           "general.experiment_name=jopp3d",
           f"general.seed={seed}",
           f"general.checkpoint={checkpoint}",
           "general.train_mode=false",
           "data.test_mode=test",
           f"data.num_labels={num_labels}",
           f"general.num_targets={num_labels + 1}",
           "data.batch_size=4",
           f"model.num_queries={num_queries}",
           "general.topk_per_image=-1",
           "general.use_dbscan=false",
           "general.save_visualizations=false",
           f"general.scene_path={ply_path}",
           f"general.mask_save_dir={work_dir}",
           f"hydra.run.dir={os.path.join(work_dir, 'hydra')}"]
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "3"))
    subprocess.run(cmd, cwd=os.path.abspath(MASK3D_DIR), check=True, env=env)
    name = os.path.splitext(os.path.basename(ply_path))[0]
    masks = np.asarray(torch.load(os.path.join(work_dir, name + "_masks.pt"))) > 0
    save_masks(out_path, masks)
    return masks
