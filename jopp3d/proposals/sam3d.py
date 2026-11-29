"""JOPP-3D(f) proposals: Segment Anything 3D adapted to panoramic captures.

Adapted from Segment Anything 3D (Y. Yang et al., https://github.com/Pointcept/SegmentAnything3D,
MIT License).

SAM's automatic masks of every tangent view are lifted to 3D with the view's depth
and pose. SAM3D merges consecutive video frames. Panoramic captures need not overlap
much, so the merging runs in two stages:

1. local merge: the tangent views of one panorama, in order, with ``local_ratio``;
2. global merge: the merged panoramas, with ``global_ratio``. Hallways use twice
   that ratio by default (``hallway_factor``).

Two point groups are merged when the share of their matched points (closer than
1.5 voxels) reaches the ratio. The merged groups are transferred to the scene cloud
by nearest neighbour. Points farther than ``max_distance`` from the lifted views,
together with the points of groups under ``min_group`` points, form one extra
proposal.

The voxelization and pairwise merging follow SAM3D's code, with its per-point
loops vectorized.
"""
import numpy as np
from scipy.spatial import cKDTree


# --- SAM3D utilities -----------------------------------------------------------------

def _fnv_hash(arr):
    """FNV64-1A hash of non-negative integer rows."""
    arr = arr.astype(np.uint64, copy=True)
    hashed = np.uint64(14695981039346656037) * np.ones(arr.shape[0], dtype=np.uint64)
    for j in range(arr.shape[1]):
        hashed *= np.uint64(1099511628211)
        hashed = np.bitwise_xor(hashed, arr[:, j])
    return hashed


def voxelize(cloud, voxel_size):
    """Keep one point per voxel (SAM3D's 'train' mode); modifies and returns ``cloud``."""
    discrete = np.floor(cloud["coord"] / np.array(voxel_size)).astype(int)
    discrete -= discrete.min(0)
    key = _fnv_hash(discrete)
    idx_sort = np.argsort(key)
    _, count = np.unique(key[idx_sort], return_counts=True)
    keep = idx_sort[np.cumsum(np.insert(count, 0, 0)[0:-1])]
    for k in ("coord", "color", "group"):
        cloud[k] = cloud[k][keep]
    return cloud


def num_to_natural(group):
    """Relabel groups to 0..n-1 in increasing order; -1 stays -1."""
    if np.all(group == -1):
        return group
    unique = np.unique(group[group != -1])
    mapping = np.full(np.max(unique) + 2, -1)
    mapping[unique + 1] = np.arange(len(unique))
    return mapping[group + 1]


def remove_small_group(group, th):
    values, counts = np.unique(group, return_counts=True)
    out = group.copy()
    small = values[counts < th]
    out[np.isin(group, small)] = -1
    return out


def _matches(query_points, ref_points, radius):
    """(i, j): query point i and its nearest reference point j, where closer than ``radius``."""
    dist, nearest = cKDTree(ref_points).query(query_points, k=1)
    i = np.flatnonzero(dist < radius)
    return i, nearest[i]


def _merge_groups(group_0, group_1, i, j, ratio):
    """Relabel ``group_1`` with the groups of ``group_0`` it overlaps (SAM3D's cal_group).

    ``group_1`` is modified in place and returned. Pairs (i, j) match point i of
    cloud 1 to point j of cloud 0.
    """
    group_1[group_1 != -1] += group_0.max() + 1
    v0, c0 = np.unique(group_0, return_counts=True)
    count_0 = dict(zip(v0, c0))
    v1, c1 = np.unique(group_1, return_counts=True)
    count_1 = dict(zip(v1, c1))

    gi, gj = group_1[i], group_0[j]
    unassigned = gi == -1
    group_1[i[unassigned]] = gj[unassigned]
    valid = ~unassigned & (gj != -1)
    gi, gj = gi[valid], gj[valid]
    if not len(gi):
        return group_1
    # overlap counts per (group_i, group_j), keeping the order of first appearance
    pairs = np.stack([gi, gj], axis=1)
    uniq, first, counts = np.unique(pairs, axis=0, return_index=True, return_counts=True)
    order = np.argsort(first, kind="stable")
    uniq, first, counts = uniq[order], first[order], counts[order]
    best = {}
    for (a, b), cnt in zip(uniq, counts):  # first maximum in order of appearance, like argmax over a dict
        if a not in best or cnt > best[a][1]:
            best[a] = (b, cnt)
    for a, (b, cnt) in best.items():
        total = min(count_0[b], count_1[a]).astype(np.float32)
        if int(cnt) / total >= ratio:  # Python int / float32, as in SAM3D
            group_1[group_1 == a] = b
    return group_1


def _merge_sequence(clouds, voxel_size, ratio, min_group):
    """Merge clouds one after the other into the first (SAM3D's cal_2_scenes)."""
    if len(clouds) == 1:
        return clouds[0]
    merged = voxelize(clouds[0], voxel_size)
    for cloud in clouds[1:]:
        merged["group"] = remove_small_group(merged["group"], min_group)
        cloud["group"] = remove_small_group(cloud["group"], min_group)
        if np.isnan(merged["coord"]).any():
            return None if np.isnan(cloud["coord"]).any() else cloud
        if np.isnan(cloud["coord"]).any():
            return merged
        i, j = _matches(cloud["coord"], merged["coord"], 1.5 * voxel_size)
        group_1 = _merge_groups(merged["group"], cloud["group"], i, j, ratio)
        cloud["group"] = group_1
        i, j = _matches(merged["coord"], cloud["coord"], 1.5 * voxel_size)
        group_0 = _merge_groups(group_1, merged["group"], i, j, ratio)
        merged["coord"] = np.concatenate((merged["coord"], cloud["coord"]), axis=0)
        merged["color"] = np.concatenate((merged["color"], cloud["color"]), axis=0)
        merged["group"] = num_to_natural(np.concatenate((group_0, group_1), axis=0))
        merged = voxelize(merged, voxel_size)
    return merged


# --- lifting SAM masks -----------------------------------------------------------------

def sam_groups(image, mask_generator):
    """(h, w) group id per pixel from SAM's automatic masks; -1 where none."""
    masks = mask_generator.generate(image)
    groups = np.full(image.shape[:2], -1, dtype=int)
    for k, i in enumerate(reversed(range(len(masks)))):
        groups[masks[i]["segmentation"]] = k
    return groups


def lift_view(bgr, depth, K, pose, groups, depth_scale=512.0):
    """World points of a tangent view with their colour and SAM group."""
    valid = depth != 0
    colors = bgr[valid][:, ::-1]
    x, y = np.meshgrid(np.linspace(0, depth.shape[1] - 1, depth.shape[1]),
                       np.linspace(0, depth.shape[0] - 1, depth.shape[0]))
    z = (depth / depth_scale)[valid]
    points = np.ones((z.shape[0], 4))
    points[:, 0] = (x[valid] - K[0, 2]) * z / K[0, 0]
    points[:, 1] = (y[valid] - K[1, 2]) * z / K[1, 1]
    points[:, 2] = z
    world = np.dot(points, np.transpose(pose))
    return dict(coord=world[:, :3], color=colors, group=num_to_natural(groups[valid]))


def sam3d_proposals(panoramas, scene_points, voxel_size=0.02, local_ratio=0.2, global_ratio=0.2,
                    min_group=50, max_distance=0.6):
    """Class-agnostic proposals on ``scene_points`` from lifted SAM masks.

    Args:
        panoramas: list over panoramas of lists of lifted views (``lift_view`` dicts).
        scene_points: (N, 3) cloud the proposals are transferred to.

    Returns:
        (N, M) bool proposals; the last one holds the points no group reached.
    """
    merged = []
    for views in panoramas:
        views = [voxelize(v, voxel_size) for v in views if len(v["coord"])]
        if views:
            cloud = _merge_sequence(views, voxel_size, local_ratio, min_group)
            if cloud is not None:
                merged.append(cloud)
    if not merged:
        raise ValueError("no panorama produced lifted SAM masks")
    cloud = _merge_sequence(merged, voxel_size, global_ratio, min_group)
    if cloud is None:
        raise ValueError("global merge failed: lifted points contain NaN")
    groups = num_to_natural(remove_small_group(cloud["group"], min_group))

    dist, nearest = cKDTree(cloud["coord"]).query(scene_points, k=1)
    group = groups[nearest].astype(np.int16)
    group[dist > max_distance] = -1
    group = num_to_natural(group)
    group[group < 0] = group.max() + 1
    num = int(group.max()) + 1
    masks = np.zeros((scene_points.shape[0], num), dtype=bool)
    masks[np.arange(scene_points.shape[0]), group] = True
    return masks
