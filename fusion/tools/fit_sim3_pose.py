"""Fit the cache -> laser-scan Sim(3) for evaluation (+ optional ICP to the scan).

role_c_eval/fit_sim3.py fits Umeyama on camera centres. That fails on Bonn with MonST3R:
the camera paths are short (balloon ~15 cm, crowd2 ~4 cm, synchronous ~0.3 cm), so the
rotation is unconstrained and MonST3R's translation scale is unreliable (off by -17% to +115%),
while its depth scale is steady. Two starting fits are computed here:

  pixels (default)  cache depth and Bonn sensor depth on the same static pixels give 3D-3D
                    pairs (cache world <-> scan); trimmed Umeyama on those. Needs no camera
                    motion and no trajectory scale.
  pose              rotation from camera orientations, scale/translation from camera centres
                    (only sensible when the camera moves a lot).

--icp then refines the chosen start by trimmed ICP of static depth points onto the scan
points in the GT .npz. Every candidate is scored by how far static depth points land from
the scan; that table is the check. The sensor depth / GT scan are used only for this
evaluation alignment, never by a method.

    python -m fusion.tools.fit_sim3_pose --cache $BONN_CACHE/balloon \
        --seq $BONN_RAW/rgbd_bonn_balloon --fix role_c_eval/fixes/rgbd_bonn_balloon.json \
        --gt ~/gt/rgbd_bonn_balloon.npz --compare $SIM3/balloon/sim3.json --icp \
        --out ~/sim3_pose/balloon/sim3.json

Output has the same format as fit_sim3.py ({"scale","R","t",...}, plus every candidate under
"candidates"), so pass the folder to fusion with --sim3-root.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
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
    s = float((X * Y).sum() / max((X * X).sum(), 1e-12))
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


def _cam_points(D, K, vv, uu):
    d = D[vv, uu].astype(np.float64)
    return np.stack([(uu - K[0, 2]) / K[0, 0] * d, (vv - K[1, 2]) / K[1, 1] * d, d, np.ones_like(d)], 1)


def pixel_pairs(cache, seq, idx, T_gt, n_frames=20, stride=4, max_pts=300_000, seed=0):
    """Same static pixel in cache depth and Bonn sensor depth -> (cache world, scan) 3D pairs."""
    src, dst = [], []
    for t in np.linspace(0, cache.n - 1, min(n_frames, cache.n)).astype(int):
        fr = cache.frame(t)
        H, W = fr.depth.shape
        Db = seq.depth(idx[t]).astype(np.float32)
        Kb = seq.K.copy()
        if Db.shape != (H, W):
            Kb[0] *= W / Db.shape[1]
            Kb[1] *= H / Db.shape[0]
            Db = np.asarray(Image.fromarray(Db).resize((W, H), Image.NEAREST))
        vv, uu = np.mgrid[0:H:stride, 0:W:stride]
        ok = (fr.depth[vv, uu] > 0) & ~fr.dyn[vv, uu] & (Db[vv, uu] > 0.1) & (Db[vv, uu] < 6)
        vv, uu = vv[ok], uu[ok]
        src.append((_cam_points(fr.depth, fr.K, vv, uu) @ cache.poses[t].T)[:, :3])
        dst.append((_cam_points(Db, Kb, vv, uu) @ T_gt[t].T)[:, :3])
    src, dst = np.concatenate(src), np.concatenate(dst)
    if len(src) > max_pts:
        k = np.random.default_rng(seed).choice(len(src), max_pts, replace=False)
        src, dst = src[k], dst[k]
    return src, dst


def fit_pixels(src, dst, iters=6):
    """Trimmed Umeyama on 3D-3D pairs (drops depth-edge / mask mismatches)."""
    keep = np.ones(len(src), bool)
    for _ in range(iters):
        s, R, t = umeyama(src[keep], dst[keep])
        r = np.linalg.norm(s * src @ R.T + t - dst, axis=1)
        keep = r < max(0.05, 2.5 * np.median(r[keep]))
    return s, R, t, float(np.median(r[keep])), float(keep.mean())


def depth_points(cache, n_frames=12, stride=4, max_pts=200_000, seed=0):
    """Static, valid depth pixels of a few frames -> cache world frame (before Sim(3))."""
    out = []
    for t in np.linspace(0, cache.n - 1, min(n_frames, cache.n)).astype(int):
        fr = cache.frame(t)
        vv, uu = np.mgrid[0:fr.depth.shape[0]:stride, 0:fr.depth.shape[1]:stride]
        ok = (fr.depth[vv, uu] > 0) & ~fr.dyn[vv, uu]
        out.append((_cam_points(fr.depth, fr.K, vv[ok], uu[ok]) @ cache.poses[t].T)[:, :3])
    P = np.concatenate(out)
    if len(P) > max_pts:
        P = P[np.random.default_rng(seed).choice(len(P), max_pts, replace=False)]
    return P


def nn_stats(tree, Q):
    d, _ = tree.query(Q)
    return {"median_cm": float(np.median(d) * 100), "pct_within_5cm": float((d < 0.05).mean() * 100),
            "pct_over_10cm": float((d > 0.10).mean() * 100)}


def icp_sim3(P, G, s, R, t, schedule=(0.5,) * 5 + (0.25,) * 5 + (0.12,) * 8 + (0.06,) * 6, rigid=False):
    """Trimmed point-to-point ICP: P (cache world) -> G (scan). Returns refined s, R, t, steps run."""
    tree = cKDTree(G)
    for k, thr in enumerate(schedule):
        Q = s * P @ R.T + t
        d, j = tree.query(Q, distance_upper_bound=thr)
        ok = np.isfinite(d)
        if ok.sum() < 1000:
            print(f"  warning: ICP stopped at step {k}: only {int(ok.sum())} points within {thr} m "
                  f"(start is too far off)")
            return s, R, t, k
        s2, R2, t2 = umeyama(Q[ok], G[j[ok]])
        if rigid:
            s2 = 1.0
            t2 = G[j[ok]].mean(0) - R2 @ Q[ok].mean(0)
        s, R, t = s2 * s, R2 @ R, s2 * R2 @ t + t2
    return s, R, t, len(schedule)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seq", required=True, help="raw Bonn folder (groundtruth.txt, rgb.txt, depth/, ...)")
    ap.add_argument("--fix", default=None, help="role_c_eval/fixes/<seq>.json, same one the GT used")
    ap.add_argument("--convention", default="bonn_official")
    ap.add_argument("--init", choices=["pixels", "pose"], default="pixels", help="start for ICP / the output")
    ap.add_argument("--gt", default=None, help="GT .npz (scan points) for the depth check / --icp")
    ap.add_argument("--compare", default=None, help="existing sim3.json to compare against")
    ap.add_argument("--icp", action="store_true", help="refine on the scan points (needs --gt)")
    ap.add_argument("--icp-rigid", action="store_true", help="ICP keeps the starting scale")
    ap.add_argument("--intrinsics", default=None, help='"bonn" = use Bonn calibration instead of the cache K')
    ap.add_argument("--eval-code", default=os.path.join(REPO, "role_c_eval"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.icp and not a.gt:
        ap.error("--icp needs --gt")

    sys.path.insert(0, a.eval_code)
    from eval3d.io import BonnSequence
    from fusion.cache import Cache, load_sim3

    seq = BonnSequence(a.seq, convention=a.convention, fix=a.fix)
    cache = Cache(a.cache, intrinsics=a.intrinsics)                      # poses/depth only; its own sim3.json is ignored here
    idx = seq.indices_from_ids(cache.frame_ids)
    T_pred = cache.poses
    T_gt = np.stack([seq.pose_scan(i) for i in idx])
    if len(T_gt) != len(T_pred):
        raise SystemExit(f"{len(T_pred)} poses vs {len(T_gt)} frame ids")

    C = T_gt[:, :3, 3]
    print("GT camera centre spread (std per principal axis, cm):",
          np.round(np.linalg.svd(C - C.mean(0), compute_uv=False) / np.sqrt(len(C)) * 100, 1))

    rows = {}
    src, dst = pixel_pairs(cache, seq, idx, T_gt)
    s, R, t, res, kept = fit_pixels(src, dst)
    rows["pixels"] = (s, R, t)
    print(f"pixels fit: scale {s:.4f}  on {len(src):,} pixel pairs, median residual {res * 100:.1f} cm, "
          f"{kept * 100:.0f}% kept   ATE {ate(s, R, t, T_pred, T_gt) * 100:.1f} cm")

    s, R, t, resid = fit_pose_sim3(T_pred, T_gt)
    rows["pose"] = (s, R, t)
    print(f"pose fit:   scale {s:.4f}  ATE {ate(s, R, t, T_pred, T_gt) * 100:.1f} cm  "
          f"rotation residual median {np.median(resid):.2f} deg, max {resid.max():.2f} deg"
          + ("   (WARNING: scale <= 0, camera barely moves)" if s <= 0 else ""))

    if a.compare:
        S, _ = load_sim3(a.compare)
        sc = float(abs(np.linalg.det(S[:3, :3])) ** (1 / 3))
        rows["compare"] = (sc, S[:3, :3] / sc, S[:3, 3])
        print(f"compare:    scale {sc:.4f}  ATE {ate(*rows['compare'], T_pred, T_gt) * 100:.1f} cm")
    print("rotation of pixels fit vs pose fit: "
          f"{rot_angle_deg(rows['pixels'][1], rows['pose'][1]):.2f} deg")

    info = {}
    if a.gt:
        g = np.load(a.gt)
        G = g["points"]
        if "observed" in g.files and g["observed"].dtype == bool and g["observed"].any():
            G = G[g["observed"]]
        tree = cKDTree(G)
        P = depth_points(cache)
        if a.icp:
            s0, R0, t0 = rows[a.init]
            s1, R1, t1, steps = icp_sim3(P, G, s0, R0, t0, rigid=a.icp_rigid)
            rows["icp"] = (s1, R1, t1)
            print(f"icp from {a.init}: {steps} steps, moved it by {rot_angle_deg(R0, R1):.2f} deg, "
                  f"scale x{s1 / s0:.4f}, ATE {ate(s1, R1, t1, T_pred, T_gt) * 100:.1f} cm")
        print(f"static depth points ({len(P):,}) -> nearest observed scan point:")
        for k, (ss, RR, tt) in rows.items():
            st = nn_stats(tree, ss * P @ RR.T + tt)
            info[k] = st
            print(f"  {k:8s} median {st['median_cm']:6.1f} cm   within 5 cm {st['pct_within_5cm']:5.1f}%   "
                  f">10 cm {st['pct_over_10cm']:5.1f}%   scale {ss:.4f}")

    chosen = "icp" if a.icp else a.init
    s, R, t = rows[chosen]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(scale=s, R=R.tolist(), t=list(map(float, t)), ate_rmse_m=ate(s, R, t, T_pred, T_gt),
                   n_frames=int(len(idx)), method=chosen if chosen != "icp" else f"{a.init}+icp",
                   fix=a.fix, depth_check=info,
                   candidates={k: dict(scale=v[0], R=np.asarray(v[1]).tolist(), t=list(map(float, v[2])))
                               for k, v in rows.items()},
                   note="p_scan = scale * R @ p_cache + t"),
              open(a.out, "w"), indent=2)
    print(f"wrote {a.out} ({chosen})")


if __name__ == "__main__":
    main()
