"""Which scale is right: MonST3R depth or MonST3R camera translations?

Compares three estimates of "scan metres per cache unit" for one sequence:
  depth      median ratio of Bonn sensor depth to cache depth on the same static pixels
             (times the scale inside Bonn's T_m, so it is in scan metres)
  trajectory ratio of GT to cache camera displacements between frames ~10 apart
  sim3 files the scale stored in each --sim3 file given
plus the cache intrinsics next to Bonn's (rescaled to the cache resolution).
Diagnostic only: the sensor depth is never used by any method.

    python -m fusion.tools.check_scale --cache $BONN_CACHE/balloon \
        --seq $BONN_RAW/rgbd_bonn_balloon --sim3 $SIM3/balloon/sim3.json ~/sim3_pose/balloon/sim3.json
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--sim3", nargs="*", default=[])
    ap.add_argument("--conf-name", default="conf")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--per-frame", action="store_true", help="print the depth scale of every sampled frame")
    ap.add_argument("--intrinsics", default=None, help='"bonn" = use Bonn calibration instead of the cache K')
    ap.add_argument("--eval-code", default=os.path.join(REPO, "role_c_eval"))
    a = ap.parse_args()

    sys.path.insert(0, a.eval_code)
    from eval3d.io import BonnSequence
    from fusion.cache import Cache, load_sim3

    c = Cache(a.cache, conf_name=a.conf_name, intrinsics=a.intrinsics)
    seq = BonnSequence(a.seq)
    idx = seq.indices_from_ids(c.frame_ids)
    T_gt = np.stack([seq.pose_scan(i) for i in idx])
    m_tm = float(abs(np.linalg.det(T_gt[0][:3, :3])) ** (1 / 3))   # ~1.06: T_m's scale, sensor m -> scan m

    ratios, per_frame, rows = [], [], []
    for t in range(0, c.n, a.every):
        fr = c.frame(t)
        Db = seq.depth(idx[t]).astype(np.float32)
        if Db.shape != fr.depth.shape:
            Db = np.asarray(Image.fromarray(Db).resize(fr.depth.shape[::-1], Image.NEAREST))
        ok = (Db > 0.1) & (Db < 6) & (fr.depth > 0) & ~fr.dyn
        if ok.sum() < 500:
            continue
        r = Db[ok] / fr.depth[ok]
        ratios.append(r)
        per_frame.append(np.median(r))
        valid = (Db > 0.1) & (Db < 6) & (fr.depth > 0)
        rows.append((t, np.median(r) * m_tm, fr.dyn.mean(), np.median(fr.depth[ok]) * np.median(r) * m_tm,
                     ok.sum(), (np.median((Db / np.where(fr.depth > 0, fr.depth, np.nan))[valid & fr.dyn]) * m_tm
                                if (valid & fr.dyn).sum() > 200 else float("nan"))))
    r = np.concatenate(ratios)
    depth_scale = float(np.median(r)) * m_tm
    pf = np.array(per_frame) * m_tm

    Cp, Cg = c.poses[:, :3, 3], T_gt[:, :3, 3]
    k = 10
    dp = np.linalg.norm(Cp[k:] - Cp[:-k], axis=1)
    dg = np.linalg.norm(Cg[k:] - Cg[:-k], axis=1)
    good = dg > 0.02
    traj_scale = float(np.median(dg[good] / dp[good])) if good.any() else float("nan")

    print(f"{os.path.basename(os.path.normpath(a.cache))}: scan metres per cache unit")
    print(f"  depth       {depth_scale:8.4f}   (per frame: min {pf.min():.3f}  median {np.median(pf):.3f}  "
          f"max {pf.max():.3f}; pixel ratio IQR {np.percentile(r, 25) * m_tm:.3f}-{np.percentile(r, 75) * m_tm:.3f})")
    print(f"  trajectory  {traj_scale:8.4f}   (median over {int(good.sum())} frame pairs {k} apart, GT path moved > 2 cm)")
    for p in a.sim3:
        S, _ = load_sim3(p)
        print(f"  sim3        {abs(np.linalg.det(S[:3, :3])) ** (1 / 3):8.4f}   {p}")
    print(f"  depth / trajectory = {depth_scale / traj_scale:.3f}")

    if a.per_frame:
        print("  frame  scale  dyn-mask%  median depth (m)  static px  scale on dyn px")
        for t, sc, dy, md, n, sd in rows:
            print(f"  {t:5d}  {sc:6.3f}  {dy * 100:8.1f}  {md:15.2f}  {n:9d}  {sd:12.3f}")
        S = np.array([r[1] for r in rows]); Dy = np.array([r[2] for r in rows])
        if len(S) > 2 and Dy.std() > 0 and S.std() > 1e-9:
            print(f"  corr(scale, dyn-mask fraction) = {np.corrcoef(S, Dy)[0, 1]:+.2f}")
    H, W = c.frame(0).depth.shape
    sx, sy = W / seq.W, H / seq.H
    Kb = seq.K
    Kc = np.load(os.path.join(a.cache, "intrinsics.npy")).reshape(-1, 3, 3)[0]   # the cache's own estimate
    print(f"intrinsics at {W}x{H}: cache fx {Kc[0, 0]:.1f} fy {Kc[1, 1]:.1f} cx {Kc[0, 2]:.1f} cy {Kc[1, 2]:.1f} | "
          f"Bonn rescaled fx {Kb[0, 0] * sx:.1f} fy {Kb[1, 1] * sy:.1f} cx {Kb[0, 2] * sx:.1f} cy {Kb[1, 2] * sy:.1f}"
          f"  (fx ratio {Kc[0, 0] / (Kb[0, 0] * sx):.3f})")
    if abs(sx - sy) > 0.01:
        print(f"  note: cache aspect differs from Bonn ({sx:.3f} vs {sy:.3f}): the cache may be cropped, so the "
              f"nearest-neighbour depth comparison above is only approximate")


if __name__ == "__main__":
    main()
