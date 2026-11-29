"""Step 3: per-sequence ground truth -> gt/<seq>.npz with
points, observed (G_obs), revealed (R), first_visible, and the frame list used.

Use the SAME frames as the MonST3R cache (pass its frame_ids.txt), so that
frame numbers in accept_log.npz and first_visible mean the same thing.

    python prepare_sequence_gt.py --seq data/rgbd_bonn_balloon --gt data/gt_scan_1cm.npy \
        --frame-ids cache/bonn/rgbd_bonn_balloon/frame_ids.txt --out gt/rgbd_bonn_balloon.npz

Without a cache yet, choose frames directly (match what Role A will use):
        --start 30 --stride 1 --num 110
"""
import argparse
import os

import numpy as np
from scipy.spatial import cKDTree

from eval3d.geometry import voxel_downsample
from eval3d.io import BonnSequence, save_json, write_ply
from eval3d.visibility import compute_visibility


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame-ids", default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--num", type=int, default=None)
    ap.add_argument("--convention", default="bonn_official")
    ap.add_argument("--depth-scale", type=float, default=5000.0)
    ap.add_argument("--gt-voxel", type=float, default=0.02,
                    help="spacing of reference points used for metrics (default 2 cm)")
    ap.add_argument("--crop-margin", type=float, default=1.0)
    ap.add_argument("--tol-abs", type=float, default=0.05)
    ap.add_argument("--tol-rel", type=float, default=0.02)
    ap.add_argument("--dyn-dist", type=float, default=0.10)
    ap.add_argument("--min-hidden", type=int, default=3)
    ap.add_argument("--debug-ply", action="store_true")
    ap.add_argument("--fix", default=None, help="fix.json from diagnose_alignment.py (only if it said so)")
    a = ap.parse_args()

    seq = BonnSequence(a.seq, depth_scale=a.depth_scale, convention=a.convention, fix=a.fix)
    idx = seq.select(a.frame_ids, a.start, a.stride, a.num)
    print(f"{seq.name}: {len(idx)} frames")

    G_full = np.load(a.gt).astype(np.float64)
    tree_full = cKDTree(G_full)
    # Crop the scan to the area around this sequence's cameras (8 m covers the sensor range).
    C = np.stack([seq.pose_scan(i)[:3, 3] for i in idx])
    lo, hi = C.min(0) - 8.0, C.max(0) + 8.0
    G = G_full[np.all((G_full > lo) & (G_full < hi), axis=1)]
    if a.gt_voxel > 0:
        G = voxel_downsample(G, a.gt_voxel)
    print(f"reference points near the sequence: {len(G):,}")

    vis = compute_visibility(G, seq, idx, a.tol_abs, a.tol_rel, a.dyn_dist,
                             min_hidden=a.min_hidden, tree=tree_full)
    # Final reference set = everything observed, plus a margin, for accuracy.
    Go = G[vis["observed"]]
    lo, hi = Go.min(0) - a.crop_margin, Go.max(0) + a.crop_margin
    keep = np.all((G > lo) & (G < hi), axis=1)
    out = {k: v[keep] for k, v in vis.items()}
    out["points"] = G[keep].astype(np.float32)
    out["frame_indices"] = idx
    out["frame_timestamps"] = seq.rgb_ts[idx]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **out)

    n_obs, n_rev = int(out["observed"].sum()), int(out["revealed"].sum())
    summary = dict(sequence=seq.name, frames=len(idx), reference_points=int(keep.sum()),
                   observed=n_obs, revealed=n_rev, revealed_pct_of_observed=100 * n_rev / max(n_obs, 1),
                   params=vars(a))
    save_json(a.out.replace(".npz", "_summary.json"), summary)
    print(f"G_obs: {n_obs:,} points   R (revealed): {n_rev:,} points  -> {a.out}")

    if a.debug_ply:
        P = out["points"]
        col = np.tile([120, 120, 120], (len(P), 1))  # grey: never seen
        col[out["observed"]] = [60, 140, 230]        # blue: observed
        col[out["revealed"]] = [240, 160, 20]        # orange: revealed
        write_ply(a.out.replace(".npz", "_debug.ply"), P, col)


if __name__ == "__main__":
    main()
