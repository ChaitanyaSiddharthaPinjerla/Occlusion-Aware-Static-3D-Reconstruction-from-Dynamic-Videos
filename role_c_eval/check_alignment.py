"""Step 2 (most important): prove the ground-truth poses line up with the laser scan.

Turns the SENSOR depth of a few frames into 3D points with the GROUND-TRUTH
poses, and measures how close they land to the scan. It tries every pose
convention and both common depth scales, and prints which combination works.

Expected on a good alignment: median distance ~1-2 cm, >85% of points within
5 cm (people in the scene make up most of the rest; use rgbd_bonn_static for
the cleanest check).

    python check_alignment.py --seq data/rgbd_bonn_balloon --gt data/gt_scan_1cm.npy
"""
import argparse
import itertools

import numpy as np
from scipy.spatial import cKDTree

from eval3d.geometry import CONVENTIONS, backproject, transform, voxel_downsample
from eval3d.io import BonnSequence, write_ply


def fuse(seq, idx, stride=4):
    pts = []
    for i in idx:
        Pc, _ = backproject(seq.depth(i), seq.K, stride=stride)
        pts.append(transform(seq.pose_scan(i), Pc))
    return voxel_downsample(np.concatenate(pts), 0.02)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--gt", required=True, help="output of prepare_gt.py")
    ap.add_argument("--frames", type=int, default=10, help="frames spread over the sequence")
    ap.add_argument("--conventions", default=",".join(CONVENTIONS))
    ap.add_argument("--depth-scales", default="5000,1000")
    ap.add_argument("--out-ply", default=None, help="overlay for viewing (scan grey, fused red)")
    ap.add_argument("--fix", default=None, help="fix.json from diagnose_alignment.py (only if it said so)")
    a = ap.parse_args()

    G = np.load(a.gt).astype(np.float64)
    tree = cKDTree(G)
    results = []
    for conv, ds in itertools.product(a.conventions.split(","), map(float, a.depth_scales.split(","))):
        seq = BonnSequence(a.seq, depth_scale=ds, convention=conv, fix=a.fix)
        idx = np.linspace(0, len(seq) - 1, a.frames).astype(int)
        P = fuse(seq, idx)
        if len(P) == 0:
            print(f"{conv:>14s}  depth/{ds:<6.0f}  no valid depth (wrong depth scale?)")
            continue
        d, _ = tree.query(P, workers=-1)
        results.append((np.median(d), conv, ds, (d < 0.05).mean() * 100, P))
        print(f"{conv:>14s}  depth/{ds:<6.0f}  median {np.median(d) * 100:7.2f} cm   "
              f"within 5 cm {(d < 0.05).mean() * 100:5.1f}%")
    if not results:
        raise SystemExit("no combination produced any points; check the sequence folder")
    best = min(results, key=lambda r: r[0])
    print(f"\nBEST: --convention {best[1]} --depth-scale {best[2]:.0f}  "
          f"(median {best[0] * 100:.2f} cm, {best[3]:.1f}% within 5 cm)")
    if best[0] > 0.05:
        print("WARNING: even the best option is off by >5 cm. Check the scan file, the "
              "sequence and the depth scale before going further.")
    if a.out_ply:
        P = best[4]
        lo, hi = P.min(0) - 0.5, P.max(0) + 0.5
        Gc = G[np.all((G > lo) & (G < hi), axis=1)]
        Gc = voxel_downsample(Gc, 0.02)
        cols = np.vstack([np.tile([160, 160, 160], (len(Gc), 1)), np.tile([230, 30, 30], (len(P), 1))])
        write_ply(a.out_ply, np.vstack([Gc, P]), cols)
        print(f"overlay written to {a.out_ply}")


if __name__ == "__main__":
    main()
