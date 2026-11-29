# Mask3D (class-agnostic proposals)

This is the class-agnostic Mask3D model that JOPP-3D runs from scratch
(`run_inference.py --mask3d`, `scripts/compute_mask3d_proposals.py`). The default
setting does not need it, because it uses the S3DIS predictions released by the
Mask3D authors.

Provenance:

- Mask3D, J. Schult et al., ICRA 2023, https://github.com/JonasSchult/Mask3D (MIT, see `LICENSE`).
- As packaged by OpenMask3D for class-agnostic masks
  (`openmask3d/class_agnostic_mask_computation`, https://github.com/OpenMask3D/openmask3d, MIT).
- Files derived from VoteNet, 3DETR and DETR keep their original headers.

Changes made for JOPP-3D:

- `trainer/trainer.py`: proposals are ranked by size instead of score, and
  proposals with fewer than 100 points are dropped. Proposals overlapping by
  more than `general.iou_threshold` (0.6) are merged rather than suppressed.
- `conf/`: the defaults are for the S3DIS Area-5 checkpoint (`data.num_labels: 13`,
  `general.num_targets: 14`, i.e. 13 classes plus no-object, and
  `general.filter_out_instances: true`), and class filtering of the ScanNet
  dataset configs is disabled.
- `get_masks_single_scene.py`: honours `general.seed`, because the decoder
  samples points at random and unseeded runs give different proposals.

The CUDA extension is built with `pip install third_party/mask3d/third_party/pointnet2`.
