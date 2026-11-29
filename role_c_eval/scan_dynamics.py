"""Find where the moving people are in a sequence, and the best frame window to use.

For every `stride`-th frame it counts "person pixels" (sensor points more than
`dyn_dist` from the static scan), then finds the `window`-frame stretch with the
most movement in view. Share the suggested start with Role A so MonST3R runs
on frames that actually contain people.

    python scan_dynamics.py --seq data/rgbd_bonn_crowd --gt data/gt_scan_1cm.npy \
        --fix fixes/rgbd_bonn_crowd.json --out logs/dyn_rgbd_bonn_crowd.json
"""
import argparse
import json

import numpy as np
from scipy.spatial import cKDTree

from eval3d.io import BonnSequence
from eval3d.visibility import dynamic_mask

BARS = " .:-=+*#%@"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--fix", default=None)
    ap.add_argument("--convention", default="bonn_official")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--window", type=int, default=110)
    ap.add_argument("--dyn-dist", type=float, default=0.25)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    s = BonnSequence(a.seq, convention=a.convention, fix=a.fix)
    tree = cKDTree(np.load(a.gt).astype(np.float64))
    frames = np.flatnonzero(s.ok)[::a.stride]
    counts = np.array([dynamic_mask(s.depth(i), s.pose_scan(i), s.K, tree, a.dyn_dist).sum() for i in frames])
    pct = counts / (s.H * s.W) * 100

    # timeline: one character per sampled frame, darker = more people in view
    top = max(pct.max(), 1e-9)
    line = "".join(BARS[min(len(BARS) - 1, int(p / top * (len(BARS) - 1) + 0.5))] for p in pct)
    print(f"\n{s.name}: {len(s)} frames, sampled every {a.stride}")
    print(f"people in view over time (each char = {a.stride} frames, '@' = {top:.1f}% of the image):")
    for k in range(0, len(line), 100):
        print(f"  frame {frames[k]:5d} |{line[k:k + 100]}|")

    # best window: most person pixels inside [start, start + window)
    full = np.zeros(len(s))
    full[frames] = pct
    best_start, best = 0, -1.0
    for st in range(0, max(1, len(s) - a.window + 1)):
        sc = full[st:st + a.window].sum()
        if sc > best:
            best_start, best = st, sc
    std = full[30:30 + a.window].sum()
    in_win = (frames >= best_start) & (frames < best_start + a.window)
    busy = (pct[in_win] > 1.0).mean() * 100 if in_win.any() else 0
    C = np.stack([s.pose_scan(i)[:3, 3] for i in range(best_start, min(len(s), best_start + a.window), 10)])
    path = np.linalg.norm(np.diff(C, axis=0), axis=1).sum() if len(C) > 1 else 0.0
    print(f"\n  standard window  (start 30): movement score {std:7.1f}")
    print(f"  BEST window (start {best_start}): movement score {best:7.1f}  "
          f"({busy:.0f}% of its frames have >1% people; camera travels {path:.2f} m)")
    if a.out:
        json.dump(dict(sequence=s.name, n_frames=len(s), stride=a.stride, sampled_frames=frames.tolist(),
                       person_pct=pct.round(3).tolist(), best_start=int(best_start), window=a.window,
                       best_score=float(best), standard_score=float(std), camera_path_m=float(path)),
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
