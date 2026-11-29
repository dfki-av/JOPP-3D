"""Open-vocabulary querying of embedded 3D proposals.

A query selects proposals by the cosine similarity between their JOPP-3D
embedding and the CLIP text embedding of a prompt. Querying a list of
prompts and painting the selected proposals in list order gives a semantic
segmentation of the whole scene.

Query files hold one ``label,prompt[,select]`` line per query; ``#`` starts a comment.

``select`` is one of
    ``argmax`` (default)  each proposal goes to the argmax query whose prompt it
                          matches best (the proposal is compared to all argmax
                          queries of the file);
    ``top:N``             the N proposals most similar to the prompt;
    ``conf:T``            every proposal with similarity >= T.

Proposals without an embedding (never visible in any view) are never selected.
"""
from dataclasses import dataclass

import clip
import numpy as np
import torch

MIN_FEATURE_NORM = 1e-3


@dataclass
class Query:
    label: str
    prompt: str
    select: str = "argmax"

    def __post_init__(self):
        kind, _, value = self.select.partition(":")
        if kind not in ("argmax", "top", "conf") or (kind != "argmax" and not value):
            raise ValueError(f"bad select {self.select!r} for query {self.prompt!r}")
        self.kind = kind
        self.value = float(value) if kind == "conf" else int(value) if kind == "top" else None


def read_queries(path):
    queries = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) not in (2, 3):
                raise ValueError(f"{path}: expected label,prompt[,select], got {line!r}")
            queries.append(Query(*parts))
    return queries


class TextEncoder:
    """Normalized CLIP text embeddings, cached per prompt."""

    def __init__(self, clip_model="ViT-L/14@336px", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _ = clip.load(clip_model, self.device)
        self._cache = {}

    def encode(self, prompts):
        missing = [p for p in prompts if p not in self._cache]
        if missing:
            with torch.no_grad():
                emb = self.model.encode_text(clip.tokenize(missing).to(self.device))
                emb = (emb / emb.norm(dim=-1, keepdim=True)).float().cpu().numpy()
            self._cache.update(zip(missing, emb))
        return np.stack([self._cache[p] for p in prompts])


def proposal_similarity(features, text_embeddings):
    """(M, P) cosine similarities and (M,) bool of proposals that have an embedding."""
    norms = np.linalg.norm(features, axis=1)
    valid = norms >= MIN_FEATURE_NORM
    sims = np.zeros((features.shape[0], text_embeddings.shape[0]), dtype=np.float32)
    sims[valid] = (features[valid] / norms[valid, None]) @ text_embeddings.T
    return sims, valid


def select_proposals(queries, sims, valid):
    """Indices of the proposals each query selects; ``sims`` columns follow ``queries``."""
    argmax_cols = [i for i, q in enumerate(queries) if q.kind == "argmax"]
    owner = np.full(sims.shape[0], -1)
    if argmax_cols:
        best = np.asarray(argmax_cols)[np.argmax(sims[:, argmax_cols], axis=1)]
        owner[valid] = best[valid]
    selected = []
    for i, q in enumerate(queries):
        if q.kind == "argmax":
            idx = np.flatnonzero(owner == i)
        elif q.kind == "top":
            order = np.argsort(-sims[:, i], kind="stable")
            idx = order[valid[order]][:q.value]
        else:
            idx = np.flatnonzero(valid & (sims[:, i] >= q.value))
        selected.append(idx)
    return selected


def paint(masks, selected, labels, num_points, residual):
    """Per-point labels: each query's proposals painted in order, the rest ``residual``."""
    out = np.full(num_points, residual, dtype=np.int16)
    for idx, label in zip(selected, labels):
        if len(idx):
            out[masks[:, idx].any(axis=1)] = label
    return out


def segment_scene(masks, features, queries, encoder, class_names, residual):
    """Full-scene semantic segmentation from a query list.

    Returns (N,) int16 indices into ``class_names``.
    """
    unknown = sorted({q.label for q in queries} - set(class_names))
    if unknown:
        raise ValueError(f"query labels not in the class list: {unknown}")
    sims, valid = proposal_similarity(features, encoder.encode([q.prompt for q in queries]))
    selected = select_proposals(queries, sims, valid)
    return paint(masks, selected, [class_names.index(q.label) for q in queries],
                 masks.shape[0], class_names.index(residual))
