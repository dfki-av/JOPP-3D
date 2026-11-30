# JOPP-3D: Joint Open Vocabulary Semantic Segmentation on Point Clouds and Panoramas

**WACV 2027** · [arXiv](https://arxiv.org/abs/2603.06168)

Sandeep Inuganti, Hideaki Kanayama, Kanta Shimizu, Mahdi Chamseddine, Soichiro Yokota, Didier Stricker, Jason Rambach

German Research Center for Artificial Intelligence (DFKI) · RPTU Kaiserslautern · Ricoh Company, Ltd.

![JOPP-3D](assets/teaser.jpg)

JOPP-3D segments 3D point clouds and panoramas jointly from natural-language queries. RGB-D
panoramas are decomposed into wide field-of-view tangential views. Class-agnostic 3D instances
are aligned with CLIP through SAM-masked crops of those views, and the resulting 3D semantics
are propagated back onto the panoramas.

![Method](assets/method.jpg)

1. **Tangential decomposition** (Sec. 3.1). Each equirectangular RGB-D panorama is sampled into
   the 20 faces of an icosahedron: 640×480 views with a 100° horizontal field of view and z-depth.
   The scene point cloud can be reconstructed from these views.
2. **3D instances** (Sec. 3.2). Class-agnostic proposals come from Mask3D (**JOPP-3D**), or
   from SAM masks of the tangent views lifted and merged in 3D (**JOPP-3D(f)**, no 3D training).
3. **Semantic alignment** (Sec. 3.2). Each proposal is projected into the K = 5 tangent views in
   which it is most visible. SAM, prompted with the projected points, masks the proposal in each
   view. The proposal's embedding is the mean of the CLIP embeddings of the masked crops.
4. **Querying.** Text prompts are matched against the proposal embeddings, which gives a 3D
   semantic segmentation.
5. **3D to panorama** (Sec. 3.3). Every panorama pixel is lifted to 3D with its depth and takes
   the label of its nearest semantic 3D point. Depth correspondence also pulls labels from the
   neighbouring rooms a panorama sees into.

## Installation

Tested on Ubuntu 22.04 with an NVIDIA RTX A6000, CUDA 11.4 (from conda) and PyTorch 1.12.1.

```bash
git clone https://github.com/dfki-av/JOPP-3D.git && cd JOPP-3D
conda env create -f environment.yml
conda activate jopp3d
TORCH_CUDA_ARCH_LIST="8.6" bash install.sh   # set the compute capability of your GPU
bash scripts/download_checkpoints.sh          # SAM ViT-H and the Mask3D S3DIS checkpoint
```

`install.sh` installs PyTorch, the Mask3D stack used by OpenMask3D (MinkowskiEngine, detectron2,
…), CLIP and Segment Anything, and this repository as the `jopp3d` package. CLIP ViT-L/14@336px
is downloaded on first use.

## Data

JOPP-3D is evaluated on Fold 1 of Stanford-2D-3D-S, which is Area 5 of S3DIS. It is split
into `area_5a` and `area_5b`. You need:

- [Stanford-2D-3D-S](https://github.com/alexsax/2D-3D-Semantics): the panoramas of `area_5a`
  and `area_5b` (`rgb`, `depth`, `pose`, `semantic`) and `semantic_labels.json` from the
  dataset's `assets/`;
- [S3DIS](http://buildingparser.stanford.edu/dataset.html) (`Stanford3dDataset_v1.2_Aligned`):
  the room point clouds and their annotations.

```
<stanford-root>/area_5a/pano/{rgb,depth,pose,semantic}/
<stanford-root>/area_5b/pano/{rgb,depth,pose,semantic}/
<stanford-root>/semantic_labels.json
<s3dis-root>/Area_5/<room>/<room>.txt
<s3dis-root>/Area_5/<room>/Annotations/
```

By default, JOPP-3D runs on the S3DIS room point clouds with the instance predictions that
Mask3D's authors released for S3DIS Area 5, from their model pre-trained on ScanNet and trained
on S3DIS ([`scannet_pretrained` visualization files](https://omnomnom.vision.rwth-aachen.de/data/mask3d/visualizations/s3dis/scannet_pretrained/area_5/)).
`run_inference.py` builds both: it converts each room's `.txt` cloud to `pointcloud.ply`
(`scripts/prepare_s3dis_pointclouds.py`), downloads the room's Mask3D visualization files and
transfers their instances onto the cloud's points (`scripts/convert_mask3d_release.py`). To run
only this preprocessing for an area:

```bash
python scripts/run_inference.py --stanford-root /data/stanford-2d-3d-s \
    --s3dis-root /data/Stanford3dDataset_v1.2_Aligned --area area_5a --data-dir data/s3dis \
    --stages pointcloud,proposals --no-reconstruct --no-mask3d
```

The downloads are cached in `data/s3dis/mask3d_release_download/Area_5_<room>/`. If you fetch
them yourself, put each room's `RGB Input.bin`, `Instances (GT).bin` and `Instances (Mask3D).bin`
there.

## Running JOPP-3D

`scripts/run_inference.py` processes one area end to end: tangential decomposition, point cloud,
proposals, semantic alignment, querying, and panoramas. Run it for `area_5a` and `area_5b`:

```bash
python scripts/run_inference.py \
    --stanford-root /data/stanford-2d-3d-s --s3dis-root /data/Stanford3dDataset_v1.2_Aligned \
    --area area_5a --data-dir data/s3dis \
    --sam-checkpoint checkpoints/sam_vit_h_4b8939.pth \
    --no-reconstruct --no-mask3d
```

Two switches choose the point cloud and the instance proposals. If you leave them out, the
script asks.

| setting | point cloud | proposals | flags |
|---|---|---|---|
| JOPP-3D (default) | S3DIS cloud | precomputed Mask3D instances | `--no-reconstruct --no-mask3d` |
| JOPP-3D | S3DIS cloud | Mask3D run locally | `--no-reconstruct --mask3d` |
| JOPP-3D, reconstruction | reconstructed from the tangent views | Mask3D run locally | `--reconstruct --mask3d` |
| JOPP-3D(f) | either | SAM masks merged in 3D | `--model jopp3d_f [--reconstruct]` |

Running Mask3D locally needs `--mask3d-checkpoint checkpoints/area5_scannet_pretrained.ckpt`
(Mask3D's S3DIS Area-5 model, pre-trained on ScanNet).
Precomputed instances exist only for the S3DIS clouds, so `--reconstruct` requires `--mask3d`.
Use `--stages` to run a subset of stages. Tangent views, point clouds, proposals and features
that already exist are reused unless you pass `--overwrite`; querying and the panoramas are
always redone.

Each stage also has its own script:

| script | stage |
|---|---|
| `scripts/decompose_panoramas.py` | tangential decomposition (`--reconstruct` also writes the reconstructed cloud) |
| `scripts/prepare_s3dis_pointclouds.py` | S3DIS room txt → `pointcloud.ply` |
| `scripts/convert_mask3d_release.py` | Mask3D's released S3DIS predictions → `proposals/mask3d_release.npz` |
| `scripts/compute_mask3d_proposals.py` | Mask3D run locally |
| `scripts/compute_sam3d_proposals.py` | JOPP-3D(f) proposals |
| `scripts/compute_features.py` | semantic alignment (`--no-sam-mask` for plain crops, `--top-k` for K) |
| `scripts/query.py` | querying, see below |
| `scripts/project_to_panoramas.py` | 3D to panorama (`--no-depth-correspondence` to use only the panorama's own room) |

Outputs of a scene, in `data/s3dis/<area>/<scene>/`:

```
tangent/{rgb,depth,pose}/<camera>_<face>.*   all 20 tangent views per panorama
tangent/views.txt                            views used for the alignment
pointcloud.ply / pointcloud_reconstructed.ply
proposals/<name>.npz                         class-agnostic 3D instances
features/<name>.npy                          one embedding per instance
semantics/<name>.npy, semantics/<name>.ply   per-point classes
panorama/<name>/<camera>.png                 per-pixel classes (255: no depth)
```

`<name>` is the proposal set: `mask3d_release`, `mask3d`, `mask3d_reconstructed`, `sam3d` or
`sam3d_reconstructed`.

## Querying

**Eval mode** writes a full-scene semantic segmentation from a query file:

```bash
python scripts/query.py eval --scene-dirs data/s3dis/area_5a/* --queries configs/queries/s3dis.csv --save-ply
```

Each line of a query file is `label,prompt[,select]`:

- `argmax` (default): each instance goes to the argmax query whose prompt it matches best;
- `top:N`: the N best-matching instances;
- `conf:T`: every instance with cosine similarity ≥ T.

Lines are painted in order, so later queries overwrite earlier ones where instances overlap.
`configs/queries/s3dis.csv` queries every S3DIS class by its name ("board" as "whiteboard"),
and points that no query claims are labelled clutter.

**Interactive mode** lets you type prompts:

```bash
python scripts/query.py interactive --scene-dir data/s3dis/area_5a/office_20 --show
query> -n 7 chair
query> -c 0.22 --label wall walls of the room
query> :save
query> :write my_queries.csv
```

`-n N` takes the N best-matching instances and `-c T` takes those above a similarity threshold.
`:save` writes the painted cloud. `:write` turns the session into a query file for eval mode.

## Evaluation

3D semantic segmentation against the S3DIS annotations:

```bash
python scripts/evaluate.py --s3dis-root /data/Stanford3dDataset_v1.2_Aligned \
    --data-dir data/s3dis --areas area_5a area_5b --proposals mask3d_release
```

- `--protocol individual` (default, as in the paper) scores every room on its own and averages
  IoU and accuracy over rooms and classes. It leaves out the rooms captured in both `area_5a`
  and `area_5b` (hallway_1, hallway_2, hallway_5, hallway_7 and lobby_1).
- `--protocol full` pools all points of all rooms, each room counted once.

Predictions on a reconstructed cloud (`--pointcloud reconstructed`) are moved to the annotated
points by nearest neighbour first.

Panoramic semantic segmentation against the Stanford-2D-3D-S semantic panoramas, pooled over all
panoramas:

```bash
python scripts/evaluate_panoramas.py --stanford-root /data/stanford-2d-3d-s \
    --semantic-labels /data/stanford-2d-3d-s/semantic_labels.json --data-dir data/s3dis
```

## Notes

- Only the 10 tangent views of the icosahedron's two middle rings are used for the semantic
  alignment, as in our experiments (`--faces middle`); `--faces all` uses all 20.
- SAM prompting during the alignment is seeded (`--alignment-seed`), and so is Mask3D (seed 0),
  so repeated runs give identical results.
- If your Stanford-2D-3D-S copy keeps the panoramas somewhere other than `<area>/pano`, pass
  `--pano-subdir`.

## Acknowledgements

This code builds on [OpenMask3D](https://github.com/OpenMask3D/openmask3d),
[Mask3D](https://github.com/JonasSchult/Mask3D),
[Segment Anything 3D](https://github.com/Pointcept/SegmentAnything3D),
[Segment Anything](https://github.com/facebookresearch/segment-anything),
[CLIP](https://github.com/openai/CLIP) and
[Spherical-Package](https://github.com/meder411/Spherical-Package); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This research was funded by the European Union
as part of the project ShieldBOT (Grant Agreement 101235093).

## Citation

```bibtex
@inproceedings{inuganti2027jopp3d,
  title     = {{JOPP-3D}: Joint Open Vocabulary Semantic Segmentation on Point Clouds and Panoramas},
  author    = {Inuganti, Sandeep and Kanayama, Hideaki and Shimizu, Kanta and Chamseddine, Mahdi and
               Yokota, Soichiro and Stricker, Didier and Rambach, Jason},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## License

MIT, see [LICENSE](LICENSE). Included third-party code keeps its own license, see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
