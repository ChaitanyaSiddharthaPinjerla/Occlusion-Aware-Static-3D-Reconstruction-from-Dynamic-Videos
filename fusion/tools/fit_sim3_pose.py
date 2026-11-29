"""Fit the cache -> laser-scan Sim(3) from full camera poses (+ optional ICP to the scan).

Why: role_c_eval/fit_sim3.py fits Umeyama on camera *centres* only. When the camera moves
mostly along one line (balloon: centre spread ~15 x 5 x 3 cm over 110 frames), the rotation
about that line is barely constrained, so the trajectory error looks fine (a few cm) while
surfaces 2-4 m away are off by tens of cm. Every frame's camera *orientation* pins the
rotation down, so here:

  1. R  = rotation closest to  sum_i R_gt_i R_pred_i^T       (chordal mean over frames)
  2. s, t from camera centres with R fixed (least squares)
  3. optional --icp: refine (s, R, t) by trimmed ICP of static cache depth points onto the
     scan points stored in the GT .npz (same idea as the hand fix). Prints how far depth
     points sit from the scan before/after, which is the check that matters.

    python -m fusion.tools.fit_sim3_pose --cache $BONN_CACHE/balloon \
        --seq $BONN_RAW/rgbd_bonn_balloon --fix role_c_eval/fixes/rgbd_bonn_balloon.json \
        --gt ~/gt/rgbd_bonn_balloon.npz --compare $SIM3/balloon/sim3.json \
        --out ~/sim3_pose/balloon/sim3.json            # add --icp to refine on the scan

Output has the same format as fit_sim3.py ({"scale","R","t",...}), so pass the folder to
fusion with --sim3-root ~/sim3_pose.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def proj_rot(M):
    """Closest proper rotation to M (also strips a uniform scale)."""
    U, _, Vt = np.linalg.svd(M)
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1
    return U @ Vt


def rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def fit_pose_sim3(T_pred, T_gt):
    """T_pred, T_gt: (N,4,4) camera-to-world. Returns s, R, t, per-frame rotation residual (deg)."""
    Rp = np.stack([proj_rot(T[:3, :3]) for T in T_pred])
    Rg = np.stack([proj_rot(T[:3, :3]) for T in T_gt])
    R = proj_rot(np.einsum("nij,nkj->ik", Rg, Rp))          # sum_i Rg_i Rp_i^T
    Cp, Cg = T_pred[:, :3, 3], T_gt[:, :3, 3]
    X = (Cp - Cp.mean(0)) @ R.T
    Y = Cg - Cg.mean(0)
    s = float((X * Y).sum() / (X * X).sum())
    t = Cg.mean(0) - s * R @ Cp.mean(0)
    resid = np.array([rot_angle_deg(R @ a, b) for a, b in zip(Rp, Rg)])
    return s, R, t, resid


def ate(s, R, t, T_pred, T_gt):
    C = s * T_pred[:, :3, 3] @ R.T + t
    return float(np.sqrt(((C - T_gt[:, :3, 3]) ** 2).sum(1).mean()))


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    X, Y = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(Y.T @ X / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / ((X ** 2).sum() / len(src)))
    return s, R, mu_d - s * R @ mu_s


def depth_points(cache, n_frames=12, stride=4, max_pts=200_000, seed=0):
    """Static, valid depth pixels of a few frames -> cache world frame (before Sim(3))."""
    out = []
    for t in np.linspace(0, cache.n - 1, min(n_frames, cache.n)).astype(int):
        fr = cache.frame(t)
        vv, uu = np.mgrid[0:fr.depth.shape[0]:stride, 0:fr.depth.shape[1]:stride]
        d = fr.depth[vv, uu]
        ok = (d > 0) & ~fr.dyn[vv, uu]
        vv, uu, d = vv[ok], uu[ok], d[ok].astype(np.float64)
        K = fr.K
        Pc = np.stack([(uu - K[0, 2]) / K[0, 0] * d, (vv - K[1, 2]) / K[1, 1] * d, d, np.ones_like(d)], 1)
        out.append((Pc @ cache.poses[t].T)[:, :3])
    P = np.concatenate(out)
    if len(P) > max_pts:
        P = P[np.random.default_rng(seed).choice(len(P), max_pts, replace=False)]
    return P


def nn_stats(tree, Q):
    d, _ = tree.query(Q)
    return {"median_cm": float(np.median(d) * 100), "pct_within_5cm": float((d < 0.05).mean() * 100),
            "pct_over_10cm": float((d > 0.10).mean() * 100)}


def icp_sim3(P, G, s, R, t, schedule=(0.5,) * 5 + (0.25,) * 5 + (0.12,) * 8 + (0.06,) * 6, rigid=False):
    """Trimmed point-to-point ICP: P (cache world) -> G (scan). Returns refined s, R, t."""
    tree = cKDTree(G)
    for thr in schedule:
        Q = s * P @ R.T + t
        d, j = tree.query(Q, distance_upper_bound=thr)
        ok = np.isfinite(d)
        if ok.sum() < 1000:
            break
        s2, R2, t2 = umeyama(Q[ok], G[j[ok]])
        if rigid:
            s2 = 1.0
            mu_q, mu_g = Q[ok].mean(0), G[j[ok]].mean(0)
            t2 = mu_g - R2 @ mu_q
        s, R, t = s2 * s, R2 @ R, s2 * R2 @ t + t2
    return s, R, t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seq", required=True, help="raw Bonn folder (groundtruth.txt, rgb.txt, ...)")
    ap.add_argument("--fix", default=None, help="role_c_eval/fixes/<seq>.json, same one the GT used")
    ap.add_argument("--convention", default="bonn_official")
    ap.add_argument("--gt", default=None, help="GT .npz (scan points) for the depth check / --icp")
    ap.add_argument("--compare", default=None, help="existing sim3.json to compare against")
    ap.add_argument("--icp", action="store_true", help="refine on the scan points (needs --gt)")
    ap.add_argument("--icp-rigid", action="store_true", help="ICP keeps the pose-fit scale")
    ap.add_argument("--eval-code", default=os.path.join(REPO, "role_c_eval"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sys.path.insert(0, a.eval_code)
    from eval3d.io import BonnSequence, read_frame_ids
    from fusion.cache import Cache, load_sim3

    seq = BonnSequence(a.seq, convention=a.convention, fix=a.fix)
    cache = Cache(a.cache)                      # poses only; its own sim3.json is ignored here
    idx = seq.indices_from_ids(read_frame_ids(os.path.join(a.cache, "frame_ids.txt")))
    T_pred = cache.poses
    T_gt = np.stack([seq.pose_scan(i) for i in idx])
    if len(T_gt) != len(T_pred):
        raise SystemExit(f"{len(T_pred)} poses vs {len(T_gt)} frame ids")

    C = T_gt[:, :3, 3]
    print("GT camera centre spread (std per principal axis, cm):",
          np.round(np.linalg.svd(C - C.mean(0), compute_uv=False) / np.sqrt(len(C)) * 100, 1))

    s, R, t, resid = fit_pose_sim3(T_pred, T_gt)
    print(f"pose fit:   scale {s:.4f}  ATE {ate(s, R, t, T_pred, T_gt) * 100:.2f} cm  "
          f"rotation residual median {np.median(resid):.2f} deg, max {resid.max():.2f} deg")

    rows = {"pose": (s, R, t)}
    if a.compare:
        S, _ = load_sim3(a.compare)
        sc = float(abs(np.linalg.det(S[:3, :3])) ** (1 / 3))
        rows["compare"] = (sc, S[:3, :3] / sc, S[:3, 3])
        print(f"compare:    scale {sc:.4f}  ATE {ate(*rows['compare'], T_pred, T_gt) * 100:.2f} cm  "
              f"rotation differs from pose fit by {rot_angle_deg(R, rows['compare'][1]):.2f} deg")

    info = {}
    if a.gt:
        g = np.load(a.gt)
        G = g["points"]
        if "observed" in g.files and g["observed"].dtype == bool and g["observed"].any():
            G = G[g["observed"]]
        tree = cKDTree(G)
        P = depth_points(cache)
        if a.icp:
            rows["icp"] = icp_sim3(P, G, s, R, t, rigid=a.icp_rigid)
        print(f"static depth points ({len(P):,}) -> nearest observed scan point:")
        for k, (ss, RR, tt) in rows.items():
            st = nn_stats(tree, ss * P @ RR.T + tt)
            info[k] = st
            print(f"  {k:8s} median {st['median_cm']:6.1f} cm   within 5 cm {st['pct_within_5cm']:5.1f}%   "
                  f">10 cm {st['pct_over_10cm']:5.1f}%   scale {ss:.4f}")
        if a.icp:
            s2, R2, t2 = rows["icp"]
            print(f"icp moved the pose fit by {rot_angle_deg(R, R2):.2f} deg, "
                  f"scale x{s2 / s:.4f}, ATE now {ate(s2, R2, t2, T_pred, T_gt) * 100:.2f} cm")

    s, R, t = rows["icp"] if a.icp else rows["pose"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(scale=s, R=R.tolist(), t=list(map(float, t)), ate_rmse_m=ate(s, R, t, T_pred, T_gt),
                   n_frames=int(len(idx)), method="pose+icp" if a.icp else "pose",
                   fix=a.fix, depth_check=info, note="p_scan = scale * R @ p_cache + t"),
              open(a.out, "w"), indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
