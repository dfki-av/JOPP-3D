"""Interactive open-vocabulary querying of a scene.

Each line is a query::

    [-n N | -c T] [--label L] <prompt ...>

``-n N`` paints the N proposals most similar to the prompt (default 1), and
``-c T`` paints every proposal with similarity >= T. Every query gets its own
colour and is painted over the previous ones.

Commands::

    :save [path]    write the painted cloud as PLY
    :write [path]   write the session's queries as a query file for eval mode
    :reset          clear all queries
    :help           show this text
    :quit           leave (also ``exit`` or Ctrl-D)
"""
import argparse
import os
import shlex
import time

import numpy as np
import open3d as o3d

from .semantic import Query, proposal_similarity, select_proposals

_BACKGROUND = np.array([0.77, 0.77, 0.77])


def _query_parser():
    # argparse reports bad input by raising SystemExit, which run() catches
    ap = argparse.ArgumentParser(prog="query", add_help=False)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("-n", type=int)
    group.add_argument("-c", type=float)
    ap.add_argument("--label")
    ap.add_argument("prompt", nargs="+")
    return ap


class InteractiveSession:
    def __init__(self, points, masks, features, encoder, out_dir):
        self.points = points
        self.masks = masks
        self.features = features
        self.encoder = encoder
        self.out_dir = out_dir
        self.queries = []
        self._parser = _query_parser()

    def _colors(self):
        colors = np.tile(_BACKGROUND, (self.points.shape[0], 1))
        palette = [np.array(c[:3]) for c in _tab20()]
        for k, (query, idx) in enumerate(self.queries):
            if len(idx):
                colors[self.masks[:, idx].any(axis=1)] = palette[k % len(palette)]
        return colors

    def _cloud(self):
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(self.points))
        cloud.colors = o3d.utility.Vector3dVector(self._colors())
        return cloud

    def ask(self, line):
        args = self._parser.parse_args(shlex.split(line))
        prompt = " ".join(args.prompt)
        select = f"conf:{args.c}" if args.c is not None else f"top:{args.n or 1}"
        query = Query(args.label or prompt, prompt, select)
        sims, valid = proposal_similarity(self.features, self.encoder.encode([prompt]))
        idx = select_proposals([query], sims, valid)[0]
        self.queries.append((query, idx))
        print(f"  {len(idx)} proposal(s), {int(self.masks[:, idx].any(axis=1).sum()) if len(idx) else 0} points")
        for i in idx[:20]:
            print(f"    proposal {i:4d}  similarity {sims[i, 0]:.3f}")
        return idx

    def save(self, path=None):
        path = path or os.path.join(self.out_dir, time.strftime("interactive_%Y%m%d_%H%M%S.ply"))
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        o3d.io.write_point_cloud(path, self._cloud())
        print(f"  saved {path}")

    def write_queries(self, path=None):
        path = path or os.path.join(self.out_dir, time.strftime("queries_%Y%m%d_%H%M%S.csv"))
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            f.write("# label,prompt,select  (written by an interactive session)\n")
            for q, _ in self.queries:
                f.write(f"{q.label},{q.prompt},{q.select}\n")
        print(f"  wrote {path}")

    def run(self, show=False):
        print(__doc__)
        while True:
            try:
                line = input("query> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in (":quit", ":q", "exit"):
                break
            if line == ":help":
                print(__doc__)
            elif line == ":reset":
                self.queries = []
            elif line.startswith(":save"):
                self.save(line[len(":save"):].strip() or None)
            elif line.startswith(":write"):
                self.write_queries(line[len(":write"):].strip() or None)
            elif line.startswith(":"):
                print(f"  unknown command {line!r}; see :help")
            else:
                try:
                    self.ask(line)
                except (SystemExit, ValueError):
                    print("  could not parse the query; see :help")
                    continue
                if show:
                    o3d.visualization.draw_geometries([self._cloud()], window_name=line)


def _tab20():
    import matplotlib.cm
    return [matplotlib.cm.tab20(i) for i in range(20)]
