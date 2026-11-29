"""Step 4 (with Role A): align MonST3R's world frame to the scan frame.

MonST3R poses have an unknown scale and an arbitrary origin. Umeyama finds the
similarity transform (scale s, rotation R, translation t) that best maps the
MonST3R camera centres onto the ground-truth camera centres in the scan frame:

    p_scan = s * R @ p_monst3r + t

It writes cache/<seq>/sim3.json and prints ATE (camera trajectory error) after
alignment, which is Role A's backbone check.

    python fit_sim3.py --cache cache/bonn/rgbd_bonn_balloon --seq data/rgbd_bonn_balloon
"""
import argparse
import os

import numpy as np

from eval3d.geometry import ate_rmse, umeyama
from eval3d.io import BonnSequence, load_poses_txt, read_frame_ids, save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--convention", default="bonn_official")
    ap.add_argument("--out", default=None, help="default: <cache>/sim3.json")
    ap.add_argument("--fix", default=None, help="fix.json from diagnose_alignment.py (only if it said so)")
    a = ap.parse_args()

    seq = BonnSequence(a.seq, convention=a.convention, fix=a.fix)
    T_pred = load_poses_txt(os.path.join(a.cache, "poses.txt"))
    idx = seq.indices_from_ids(read_frame_ids(os.path.join(a.cache, "frame_ids.txt")))
    if len(idx) != len(T_pred):
        raise SystemExit(f"poses.txt has {len(T_pred)} poses but frame_ids.txt has {len(idx)} ids")
    C_pred = T_pred[:, :3, 3]
    C_gt = np.stack([seq.pose_scan(i)[:3, 3] for i in idx])
    if np.ptp(C_pred, axis=0).max() < 1e-6:
        raise SystemExit("predicted camera centres do not move; a Sim(3) fit is impossible")
    s, R, t = umeyama(C_pred, C_gt, with_scale=True)
    aligned = (s * (R @ C_pred.T)).T + t
    ate = ate_rmse(aligned, C_gt)
    out = a.out or os.path.join(a.cache, "sim3.json")
    save_json(out, dict(scale=s, R=R, t=t, ate_rmse_m=ate, n_frames=len(idx),
                        note="p_scan = scale * R @ p_monst3r + t"))
    print(f"scale {s:.4f}   ATE RMSE {ate * 100:.2f} cm over {len(idx)} frames  -> {out}")


if __name__ == "__main__":
    main()
