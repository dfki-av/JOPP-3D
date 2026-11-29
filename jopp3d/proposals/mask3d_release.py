"""Mask3D's released S3DIS predictions, transferred onto the S3DIS room clouds.

By default, JOPP-3D uses the instance proposals that the Mask3D authors
released for S3DIS Area 5 (ScanNet-pretrained, S3DIS-finetuned model), rather
than running Mask3D again. They are published as pyviz3d visualizations,
one folder per room::

    <RELEASE_URL>/area_5/Area_5_<room>/{RGB Input,Instances (GT),Instances (Mask3D)}.bin

A visualization lists points in Mask3D's own order, with an instance colour per
point. ``transfer_to_room`` maps those instances onto the points of the S3DIS
room txt, in file order:

1. The GT visualization is grouped by GT instance. Each group is matched to an
   ``Annotations/*.txt`` file by its point count and its first point's colour.
   This gives every txt point its counterpart in the visualization.
2. Every point of the Mask3D visualization is matched to the visualization
   point at the same position (zero distance). Its instance is assigned to the
   corresponding txt point. A point can collect several instances, so
   proposals may overlap.

Instance identities are the visualization colours, read as signed bytes and
joined as decimal strings. About 1% of S3DIS points are exact duplicates, and
for those the nearest-neighbour search picks one of several coincident points.
The search uses open3d's ML ops when they are installed. Without them, a KD-tree
is used, which can break these ties differently: the proposals are then the same
up to which duplicate of a coincident pair carries a mask.
"""
import os
import re
import urllib.parse
import urllib.request
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

RELEASE_URL = "https://omnomnom.vision.rwth-aachen.de/data/mask3d/visualizations/s3dis/scannet_pretrained"
RELEASE_FILES = ("RGB Input.bin", "Instances (GT).bin", "Instances (Mask3D).bin")
# S3DIS annotation files are <class>_<n>.txt; this skips strays such as
# Area_5/office_36/Annotations/"wall_3 (1).txt", a duplicate of wall_3.txt.
_ANNOTATION = re.compile(r"^[A-Za-z]+_\d+\.txt$")


def download_room(area_number, room, out_dir):
    """Fetch the visualization files of one room into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    for name in RELEASE_FILES:
        dst = os.path.join(out_dir, name)
        if os.path.exists(dst):
            continue
        url = f"{RELEASE_URL}/area_{area_number}/Area_{area_number}_{room}/{urllib.parse.quote(name)}"
        urllib.request.urlretrieve(url, dst + ".part")
        os.replace(dst + ".part", dst)


def read_viz_colors(path):
    """Per-point colour identity strings of a pyviz3d .bin (xyz, normal, rgb blocks)."""
    raw = np.fromfile(path, dtype=np.byte)
    n = raw.shape[0] // 9
    colors = raw[8 * n:9 * n].reshape(-1, 3).astype(str)
    return np.char.add(np.char.add(colors[:, 0], colors[:, 1]), colors[:, 2])


def read_viz_points(path, num_points):
    """(num_points, 3) float32 positions of a pyviz3d .bin."""
    return np.fromfile(path, dtype=np.float32, count=num_points * 3).reshape(-1, 3)


def _annotation_signatures(annotation_dir):
    """Point count and first-point colour string of every Annotations/*.txt, sorted by name."""
    names = np.sort([n for n in os.listdir(annotation_dir) if _ANNOTATION.match(n)])
    counts, firsts = [], []
    for name in names:
        with open(os.path.join(annotation_dir, name)) as f:
            first = f.readline()
            counts.append(1 + sum(1 for _ in f))
        rgb = np.array(first.split()[3:6], dtype=float).astype(np.int8)
        firsts.append(str(rgb[0]) + str(rgb[1]) + str(rgb[2]))
    return np.array(counts), np.array(firsts)


def room_order(rgb_colors, gt_instances, annotation_dir):
    """Index into the visualization for every txt point, or None if the match is incomplete."""
    room_counts, room_firsts = _annotation_signatures(annotation_dir)
    groups = pd.unique(gt_instances)
    if len(groups) != len(room_counts):
        return None
    room_starts = np.insert(np.cumsum(room_counts), 0, 0)

    viz_counts, viz_firsts, cursor = [], [], 0
    for g in groups:
        count = int(np.count_nonzero(gt_instances == g))
        viz_counts.append(count)
        viz_firsts.append(rgb_colors[cursor])
        cursor += count
    viz_counts, viz_firsts = np.array(viz_counts), np.array(viz_firsts)
    viz_starts = np.insert(np.cumsum(viz_counts), 0, 0)

    order = np.zeros(len(gt_instances), dtype=int)
    unmatched = np.ones(len(groups), dtype=bool)
    for i, first in enumerate(room_firsts):
        for j in np.flatnonzero(viz_firsts == first):
            if room_counts[i] == viz_counts[j]:
                order[room_starts[i]:room_starts[i + 1]] = np.arange(viz_starts[j], viz_starts[j + 1])
                unmatched[j] = False
    return None if unmatched.any() else order


def transfer_to_room(viz_dir, annotation_dir, num_room_points):
    """Boolean proposals (num_room_points, num_instances) on the room's txt points.

    Raises ValueError when the visualization does not cover the room's points.
    """
    gt_instances = read_viz_colors(os.path.join(viz_dir, "Instances (GT).bin"))
    if len(gt_instances) != num_room_points:
        raise ValueError(f"{viz_dir}: {len(gt_instances)} visualization points, room has {num_room_points}")
    gt_points = read_viz_points(os.path.join(viz_dir, "Instances (GT).bin"), len(gt_instances))
    rgb_colors = read_viz_colors(os.path.join(viz_dir, "RGB Input.bin"))
    order = room_order(rgb_colors, gt_instances, annotation_dir)
    if order is None:
        raise ValueError(f"{viz_dir}: could not match the visualization to {annotation_dir}")

    instances = read_viz_colors(os.path.join(viz_dir, "Instances (Mask3D).bin"))
    points = read_viz_points(os.path.join(viz_dir, "Instances (Mask3D).bin"), len(instances))
    labels, inverse = np.unique(instances, return_inverse=True)

    dist, nearest = _nearest_l1(gt_points[order], points)
    hit = dist <= 0
    masks = np.zeros((num_room_points, len(labels)), dtype=bool)
    masks[nearest[hit], inverse[hit]] = True
    return masks


def _nearest_l1(reference, queries):
    """L1 distance and index of each query's nearest reference point."""
    try:
        import open3d.ml.torch as ml3d
        import torch
    except ImportError:
        warnings.warn("open3d.ml.torch is unavailable; using a KD-tree, which may break ties "
                      "between duplicated points differently from open3d.ml's search")
        return cKDTree(reference).query(queries, k=1, p=1)
    with torch.no_grad():
        ans = ml3d.layers.KNNSearch(metric="L1", return_distances=True)(
            torch.from_numpy(np.ascontiguousarray(reference)), torch.from_numpy(np.ascontiguousarray(queries)), 1)
    return ans.neighbors_distance.numpy().reshape(-1), ans.neighbors_index.numpy().reshape(-1)
