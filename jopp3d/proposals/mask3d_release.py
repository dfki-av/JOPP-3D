"""Mask3D's released S3DIS predictions, transferred onto the S3DIS room clouds.

The Mask3D authors released their S3DIS Area 5 predictions (model pre-trained on
ScanNet and trained on S3DIS) as pyviz3d visualizations, one folder per room::

    <RELEASE_URL>/area_5/Area_5_<room>/{RGB Input,Instances (GT),Instances (Mask3D)}.bin

A visualization lists points in Mask3D's own order, with an instance colour per
point. ``transfer_to_room`` maps those instances onto the points of the S3DIS
room txt, in file order:

1. The GT visualization is grouped by GT instance. Each group is matched to an
   ``Annotations/*.txt`` file by its point count and its first point's colour.
   This gives every txt point its counterpart in the visualization.
2. Every point of the Mask3D visualization is matched to the visualization
   point at the same position (zero L1 distance). Its instance is assigned to
   the corresponding txt point. A point can collect several instances, so
   proposals may overlap.
"""
import os
import re
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

RELEASE_URL = "https://omnomnom.vision.rwth-aachen.de/data/mask3d/visualizations/s3dis/scannet_pretrained"
RELEASE_FILES = ("RGB Input.bin", "Instances (GT).bin", "Instances (Mask3D).bin")
# S3DIS annotation files are <class>_<n>.txt; this skips strays such as
# Area_5/office_36/Annotations/"wall_3 (1).txt", a duplicate of wall_3.txt.
_ANNOTATION = re.compile(r"^[A-Za-z]+_\d+\.txt$")


def download_room(area_number, room, out_dir):
    """Fetch the visualization files of one room into ``out_dir``; files already there are kept."""
    os.makedirs(out_dir, exist_ok=True)
    for name in RELEASE_FILES:
        dst = os.path.join(out_dir, name)
        if not os.path.exists(dst):
            url = f"{RELEASE_URL}/area_{area_number}/Area_{area_number}_{room}/{urllib.parse.quote(name)}"
            urllib.request.urlretrieve(url, dst + ".part")
            os.replace(dst + ".part", dst)


def _colour_ids(rgb):
    """One id string per (N, 3) uint8 colour: the three bytes, read as signed values, joined."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8).view(np.int8).astype(str)
    return np.char.add(np.char.add(rgb[:, 0], rgb[:, 1]), rgb[:, 2])


def read_viz(path):
    """Positions (N, 3) float32 and colour ids (N,) of a pyviz3d .bin file.

    The file stores N positions and N normals as float32 xyz, then N colours as rgb bytes.
    """
    raw = np.fromfile(path, dtype=np.uint8)
    n = raw.size // 27
    points = raw[:12 * n].view(np.float32).reshape(n, 3)
    return points, _colour_ids(raw[24 * n:27 * n].reshape(n, 3))


def _annotation_signatures(annotation_dir):
    """Point count and first-point colour id of every Annotations/*.txt, sorted by name."""
    counts, firsts = [], []
    for name in sorted(n for n in os.listdir(annotation_dir) if _ANNOTATION.match(n)):
        with open(os.path.join(annotation_dir, name)) as f:
            first = f.readline().split()
            counts.append(1 + sum(1 for _ in f))
        firsts.append([int(float(v)) for v in first[3:6]])
    return np.array(counts), _colour_ids(np.array(firsts, dtype=np.uint8))


def room_order(rgb_ids, gt_ids, annotation_dir):
    """Index into the visualization for every point of the room txt."""
    room_counts, room_firsts = _annotation_signatures(annotation_dir)
    groups = pd.unique(gt_ids)
    if len(groups) != len(room_counts):
        raise ValueError(f"{annotation_dir}: {len(room_counts)} annotation files, "
                         f"{len(groups)} GT instances in the visualization")
    viz_counts = pd.Series(gt_ids).value_counts()[groups].to_numpy()
    viz_starts = np.insert(np.cumsum(viz_counts), 0, 0)
    viz_firsts = rgb_ids[viz_starts[:-1]]
    room_starts = np.insert(np.cumsum(room_counts), 0, 0)

    order = np.zeros(len(gt_ids), dtype=int)
    unmatched = np.ones(len(groups), dtype=bool)
    for i, first in enumerate(room_firsts):
        for j in np.flatnonzero((viz_firsts == first) & (viz_counts == room_counts[i])):
            order[room_starts[i]:room_starts[i + 1]] = np.arange(viz_starts[j], viz_starts[j + 1])
            unmatched[j] = False
    if unmatched.any():
        raise ValueError(f"{annotation_dir}: {int(unmatched.sum())} GT instances not matched to an annotation file")
    return order


def transfer_to_room(viz_dir, annotation_dir, num_room_points):
    """Boolean proposals (num_room_points, num_instances) on the points of the room txt."""
    gt_points, gt_ids = read_viz(os.path.join(viz_dir, "Instances (GT).bin"))
    if len(gt_ids) != num_room_points:
        raise ValueError(f"{viz_dir}: {len(gt_ids)} visualization points, room has {num_room_points}")
    _, rgb_ids = read_viz(os.path.join(viz_dir, "RGB Input.bin"))
    order = room_order(rgb_ids, gt_ids, annotation_dir)

    points, instance_ids = read_viz(os.path.join(viz_dir, "Instances (Mask3D).bin"))
    instances, column = np.unique(instance_ids, return_inverse=True)
    dist, nearest = _nearest_l1(gt_points[order], points)
    hit = dist <= 0
    masks = np.zeros((num_room_points, len(instances)), dtype=bool)
    masks[nearest[hit], column[hit]] = True
    return masks


def _nearest_l1(reference, queries):
    """L1 distance and index of each query's nearest reference point (open3d's KNN search)."""
    import open3d.ml.torch as ml3d
    import torch
    with torch.no_grad():
        ans = ml3d.layers.KNNSearch(metric="L1", return_distances=True)(
            torch.from_numpy(np.ascontiguousarray(reference)), torch.from_numpy(np.ascontiguousarray(queries)), 1)
    return ans.neighbors_distance.numpy().reshape(-1), ans.neighbors_index.numpy().reshape(-1)
