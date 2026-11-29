"""Why is the alignment error what it is? Splits the sensor-vs-scan distances by cause.

    python diagnose_alignment.py --seq data/rgbd_bonn_balloon --gt data/gt_scan_1cm.npy

Reports
  A. distance percentiles for all points
  B. points grouped by how far they are from the scan (people, unscanned areas)
  C. error by distance from the camera (sensor noise grows with depth)
  D. per-frame median (a timing/sync problem shows up as frames that are much worse)
  E. ICP: the small rigid correction that best fits the scan. If it is tiny
     (< ~1 cm, < ~0.5 deg) the alignment is fine and the rest is noise/people.
     If it is large, save it with --save-fix and every script can apply it.
"""
import argparse
import json

import numpy as np
from scipy.spatial import cKDTree

from eval3d.geometry import backproject, transform, umeyama
from eval3d.io import BonnSequence


def pct(d):
    p = np.percentile(d, [25, 50, 75, 90]) * 100
    return f"25%={p[0]:5.2f}  50%={p[1]:5.2f}  75%={p[2]:5.2f}  90%={p[3]:6.2f} cm   within 5 cm {(d < .05).mean() * 100:5.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--convention", default="bonn_official")
    ap.add_argument("--depth-scale", type=float, default=5000.0)
    ap.add_argument("--save-fix", default=None, help="write the ICP correction as JSON")
    ap.add_argument("--fix", default=None, help="fix.json from diagnose_alignment.py (only if it said so)")
    a = ap.parse_args()

    seq = BonnSequence(a.seq, depth_scale=a.depth_scale, convention=a.convention, fix=a.fix)
    G = np.load(a.gt).astype(np.float64)
    tree = cKDTree(G)
    idx = np.linspace(0, len(seq) - 1, a.frames).astype(int)

    P, Z, F = [], [], []
    for k, i in enumerate(idx):
        Pc, _ = backproject(seq.depth(i), seq.K, stride=4)
        P.append(transform(seq.pose_scan(i), Pc)); Z.append(Pc[:, 2]); F.append(np.full(len(Pc), k))
    P, Z, F = np.concatenate(P), np.concatenate(Z), np.concatenate(F)
    d, _ = tree.query(P, workers=-1)

    print(f"\n{seq.name}: {len(idx)} frames, {len(P):,} sensor points\n")
    print("A. all points:            " + pct(d))
    print("B. how far sensor points are from the scan:")
    for a0, a1, why in [(0, .05, "on the scan"), (.05, .15, "noise / small misalignment"),
                        (.15, .50, "people, balloons, clutter"), (.50, 99, "areas the scan doesn't cover")]:
        m = (d >= a0) & (d < a1)
        print(f"   {a0*100:4.0f}-{min(a1,9.99)*100:4.0f} cm: {m.mean()*100:5.1f}%   ({why})")
    near = d < 0.15     # walls/floor/furniture only
    print(f"   static-looking points only: median {np.median(d[near]) * 100:.2f} cm")
    print("\nC. by depth (static-looking points):")
    for z0, z1 in [(0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 6)]:
        m = near & (Z >= z0) & (Z < z1)
        if m.sum() > 100:
            print(f"   {z0:.1f}-{z1:.1f} m: median {np.median(d[m]) * 100:5.2f} cm  ({m.sum():,} pts)")

    print("\nD. per-frame median (static-looking points):")
    meds = np.array([np.median(d[near & (F == k)]) * 100 if (near & (F == k)).sum() > 50 else np.nan
                     for k in range(len(idx))])
    print("   " + " ".join(f"{m:4.1f}" for m in meds))
    print(f"   best {np.nanmin(meds):.2f}  worst {np.nanmax(meds):.2f}  spread {np.nanstd(meds):.2f} cm")

    # E. ICP on static-looking points, shrinking the match radius
    Q = P[near]
    Q = Q[np.random.default_rng(0).choice(len(Q), min(len(Q), 200_000), replace=False)]
    d0, _ = tree.query(Q, workers=-1)
    T = np.eye(4)
    for radius in [0.10] * 10 + [0.05] * 10 + [0.03] * 10:
        Qt = transform(T, Q)
        dd, j = tree.query(Qt, workers=-1)
        m = dd < radius
        _, R, t = umeyama(Qt[m], G[j[m]], with_scale=False)
        step = np.eye(4); step[:3, :3] = R; step[:3, 3] = t
        T = step @ T
    dd, _ = tree.query(transform(T, Q), workers=-1)
    before, after = np.median(d0) * 100, np.median(dd) * 100
    ang = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
    print(f"\nE. ICP correction: translation {np.linalg.norm(T[:3, 3]) * 100:.2f} cm, rotation {ang:.2f} deg")
    print(f"   static-looking median: before {before:.2f} cm -> after {after:.2f} cm")

    # Verdict
    print("\nVERDICT:")
    if after > before - max(0.5, 0.3 * before):
        print("   Alignment is fine. The remaining error is sensor noise, people/balloons, and")
        print("   parts of the room the scan doesn't cover. Keep --convention bonn_official.")
    else:
        print("   There is a real leftover offset. Re-run with --save-fix fix.json and paste the output.")
    if a.save_fix:
        json.dump({"T_fix": T.tolist()}, open(a.save_fix, "w"), indent=2)
        print(f"   correction saved to {a.save_fix}")


if __name__ == "__main__":
    main()
