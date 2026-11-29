"""Shared voxel fusion module (Role B).

    fuse(cache_dir, rule, params, out_dir) -> results/<method>/<seq>/{static.ply, accept_log.npz,
                                                                     runtime.json, config.json}

Per frame t (in frame_ids.txt order):
  1. back-project pixels with depth > 0 and conf >= conf_min into the scan frame
     (Sim3 @ T_c2w), quantise to `voxel_size` voxels, and add unseen voxels as candidates
     (each voxel keeps the running centroid of the points that fell in it);
  2. project the centroid of EVERY candidate voxel into frame t (one vectorised call),
     read depth D(u) and classify it as visible / occluded / seen-through / unobserved
     with tolerance delta = max(delta_min, alpha * z) (metres);
  3. hand the classification to the rule, which says which voxels are in the map now;
  4. log first_seen_frame and accept_frame (latest frame the voxel entered the map).

CLI:
    python -m fusion.fuse --cache cache/bonn/rgbd_bonn_balloon --config fusion/configs/ours.json \
        --out results/ours/rgbd_bonn_balloon
    # several sequences: --cache-root cache/bonn --seqs balloon removing_obstructing_box
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.ndimage import minimum_filter

from .cache import Cache, cache_dir_for, canon
from .rules import (OCCLUDED, RULES, SEEN_THROUGH, UNOBSERVED, VISIBLE, Observation, Rule)

FUSION_DEFAULTS = dict(
    conf_name="conf",    # input files: conf | conf_cleaned   (shared by every method)
    mask_name="dynmask", #              dynmask | dynmask_enlarged
    sim3_root=None,      # folder of scan-frame sim3 fits (when the cache's own sim3.json is not scan frame)
    intrinsics=None,     # None = cache's intrinsics.npy (MonST3R's estimate) | "bonn" (calibration) | .npy path
    voxel_size=0.02,     # metres, scan frame
    conf_min=0.0,        # raw confidence needed to create a candidate voxel
    conf_ref="median",   # weight = clip(conf / conf_ref, 0, w_max); "median" = per-sequence median
    w_max=1.0,
    alpha=0.03,          # delta = max(delta_min, alpha * z)
    delta_min=0.04,
    dyn_candidates=False,  # True = dynamic-masked pixels also create candidate voxels (needed for no-mask ablation)
    vis_band=1.0,        # visible if |z - D(u)| < vis_band * delta (1.0 = as in the plan)
    edge_guard=1,        # seen-through needs min depth in a (2r+1)^2 window > z + delta (0 = off)
    near=0.1,            # metres; ignore projections closer than this
    max_depth=None,      # metres; ignore depth beyond this (far-depth noise), None = keep all
    pix_stride=1,        # back-project every k-th pixel (speed)
    causal=True,         # False = "offline" ablation: decide only after the last frame
)

_OFF = np.int64(1 << 20)


def pack_keys(ijk):
    ijk = ijk.astype(np.int64) + _OFF
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def unpack_keys(k):
    m = np.int64((1 << 21) - 1)
    return np.stack([(k >> 42) & m, (k >> 21) & m, k & m], 1) - _OFF


class VoxelStore:
    """Hash map voxel key -> row, implemented as a sorted key array (vectorised lookups).
    Rows are append-only so per-voxel arrays in the rule never need reordering."""

    def __init__(self, voxel_size):
        self.vs = voxel_size
        self.skeys = np.zeros(0, np.int64)   # sorted keys
        self.srows = np.zeros(0, np.int64)   # row of each sorted key
        self.keys = np.zeros(0, np.int64)    # key of each row
        self.sum = np.zeros((0, 3), np.float64)
        self.cnt = np.zeros(0, np.int64)
        self.rgb = np.zeros((0, 3), np.float64)
        self.first_seen = np.zeros(0, np.int32)

    def __len__(self):
        return len(self.keys)

    def lookup(self, q):
        pos = np.searchsorted(self.skeys, q)
        pos_c = np.minimum(pos, max(len(self.skeys) - 1, 0))
        found = (pos < len(self.skeys)) & (self.skeys[pos_c] == q) if len(self.skeys) else np.zeros(len(q), bool)
        rows = np.where(found, self.srows[pos_c] if len(self.srows) else 0, -1)
        return rows

    def add_points(self, P, t, rgb=None, dyn=None):
        """P (M,3) scan-frame points of one frame, dyn (M,) bool = from a dynamic-masked pixel.
        Returns (is_new, hits_static, hits_dyn): bool (n,) rows created now, and int (n,)
        number of static / dynamic pixels that landed in each voxel in this frame."""
        if len(P) == 0:
            z = np.zeros(len(self), np.int32)
            return np.zeros(len(self), bool), z, z.copy()
        dyn = np.zeros(len(P), bool) if dyn is None else dyn
        k = pack_keys(np.floor(P / self.vs))
        uk, inv = np.unique(k, return_inverse=True)
        s = np.stack([np.bincount(inv, weights=P[:, d], minlength=len(uk)) for d in range(3)], 1)
        c = np.bincount(inv, minlength=len(uk))
        rows = self.lookup(uk)
        new = rows < 0
        n0, n_new = len(self), int(new.sum())
        rows[new] = np.arange(n0, n0 + n_new)
        if n_new:
            self.keys = np.concatenate([self.keys, uk[new]])
            self.sum = np.concatenate([self.sum, np.zeros((n_new, 3))])
            self.cnt = np.concatenate([self.cnt, np.zeros(n_new, np.int64)])
            self.rgb = np.concatenate([self.rgb, np.zeros((n_new, 3))])
            self.first_seen = np.concatenate([self.first_seen, np.full(n_new, t, np.int32)])
            allk = np.concatenate([self.skeys, uk[new]])
            allr = np.concatenate([self.srows, rows[new]])
            o = np.argsort(allk, kind="stable")
            self.skeys, self.srows = allk[o], allr[o]
        self.sum[rows] += s
        self.cnt[rows] += c
        if rgb is not None:
            self.rgb[rows] += np.stack([np.bincount(inv, weights=rgb[:, d], minlength=len(uk))
                                        for d in range(3)], 1)
        is_new = np.zeros(len(self), bool)
        is_new[n0:] = True
        hd = np.zeros(len(self), np.int32)
        hd[rows] = np.bincount(inv, weights=dyn, minlength=len(uk)).astype(np.int32)
        hs = np.zeros(len(self), np.int32)
        hs[rows] = c - hd[rows]
        return is_new, hs, hd

    def centroids(self):
        return self.sum / np.maximum(self.cnt, 1)[:, None]

    def colors(self):
        return np.clip(self.rgb / np.maximum(self.cnt, 1)[:, None], 0, 255).astype(np.uint8)


def backproject(fr, p):
    """Valid pixels of frame fr -> scan-frame points (M,3), and their (v,u) indices."""
    D = fr.depth
    H, W = D.shape
    s = int(p["pix_stride"])
    vv, uu = np.mgrid[0:H:s, 0:W:s]
    d = D[vv, uu]
    ok = (d > 0) & (fr.conf[vv, uu] >= p["conf_min"]) & (d * fr.m >= p["near"])
    if not p["dyn_candidates"]:
        ok &= ~fr.dyn[vv, uu]
    if p["max_depth"] is not None:
        ok &= d * fr.m <= p["max_depth"]
    vv, uu, d = vv[ok], uu[ok], d[ok].astype(np.float64)
    K = fr.K
    x = (uu - K[0, 2]) / K[0, 0] * d
    y = (vv - K[1, 2]) / K[1, 1] * d
    Pc = np.stack([x, y, d], 1)
    P = Pc @ fr.A[:3, :3].T + fr.A[:3, 3]
    return P, vv, uu


def classify(X, fr, p, Dmin, weight_img):
    """Project scan-frame points X (n,3) into frame fr -> per-voxel case / weight / dyn."""
    n = len(X)
    case = np.zeros(n, np.int8)
    weight = np.zeros(n, np.float32)
    dyn = np.zeros(n, bool)
    if n == 0:
        return case, weight, dyn
    D, K = fr.depth, fr.K
    H, W = D.shape
    Xc = X @ fr.A_inv[:3, :3].T + fr.A_inv[:3, 3]
    z = Xc[:, 2]
    zs = np.where(z > 0, z, 1.0)
    u = np.rint(K[0, 0] * Xc[:, 0] / zs + K[0, 2]).astype(np.int64)
    v = np.rint(K[1, 1] * Xc[:, 1] / zs + K[1, 2]).astype(np.int64)
    inb = (z * fr.m > p["near"]) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    idx = np.flatnonzero(inb)
    uu, vv, zz = u[idx], v[idx], z[idx]
    d = D[vv, uu].astype(np.float64)
    good = d > 0
    if p["max_depth"] is not None:
        good &= d * fr.m <= p["max_depth"]
    idx, uu, vv, zz, d = idx[good], uu[good], vv[good], zz[good], d[good]
    tol = np.maximum(p["delta_min"], p["alpha"] * zz * fr.m) / fr.m   # back to camera units

    vis = np.abs(zz - d) < p["vis_band"] * tol     # vis_band < 1: |z-d| in [band*tol, tol) = ambiguous
    occ = d < zz - tol
    thr = d > zz + tol
    if Dmin is not None:
        thr &= Dmin[vv, uu] > zz + tol    # a nearby closer pixel => ambiguous (depth edge), skip
    c = np.zeros(len(idx), np.int8)
    c[vis], c[occ], c[thr] = VISIBLE, OCCLUDED, SEEN_THROUGH
    case[idx] = c
    weight[idx] = weight_img[vv, uu]
    weight[case == UNOBSERVED] = 0
    dyn[idx] = fr.dyn[vv, uu]
    return case, weight, dyn


def make_rule(rule, rule_params=None):
    if isinstance(rule, Rule):
        return rule
    return RULES[rule](**(rule_params or {}))


def fuse(cache_dir, rule="ours", params=None, out_dir=None, verbose=True):
    """Run fusion on one cache folder. params = {"fusion": {...}, "rule_params": {...}}
    (a flat dict is also accepted: keys in FUSION_DEFAULTS go to fusion, the rest to the rule)."""
    params = dict(params or {})
    if "fusion" in params or "rule_params" in params:
        fp, rp = dict(params.get("fusion", {})), dict(params.get("rule_params", {}))
    else:
        fp = {k: v for k, v in params.items() if k in FUSION_DEFAULTS}
        rp = {k: v for k, v in params.items() if k not in FUSION_DEFAULTS}
    unknown = set(fp) - set(FUSION_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown fusion params: {sorted(unknown)}")
    p = {**FUSION_DEFAULTS, **fp}
    R = make_rule(rule, rp)

    cache = Cache(cache_dir, load_rgb=True, conf_name=p["conf_name"], mask_name=p["mask_name"],
                  sim3_root=p["sim3_root"], intrinsics=p["intrinsics"])
    conf_ref = cache.conf_median() if p["conf_ref"] == "median" else float(p["conf_ref"])
    conf_ref = conf_ref if conf_ref > 0 else 1.0
    store = VoxelStore(p["voxel_size"])
    accepted = np.zeros(0, bool)
    accept_frame = np.zeros(0, np.int32)
    t_total, case_counts = 0.0, np.zeros(4, np.int64)

    for t in range(len(cache)):
        fr = cache.frame(t)           # disk I/O is not counted in the runtime
        t0 = time.perf_counter()
        P, vv, uu = backproject(fr, p)
        rgb = fr.rgb[vv, uu].astype(np.float64) if fr.rgb is not None else None
        is_new, hits_static, hits_dyn = store.add_points(P, t, rgb, fr.dyn[vv, uu])
        n = len(store)
        R.grow(n)
        accepted = np.concatenate([accepted, np.zeros(n - len(accepted), bool)])
        accept_frame = np.concatenate([accept_frame, np.full(n - len(accept_frame), -1, np.int32)])

        weight_img = np.clip(fr.conf / conf_ref, 0, p["w_max"]).astype(np.float32)
        Dmin = None
        if p["edge_guard"]:
            Dmin = minimum_filter(fr.depth, size=2 * int(p["edge_guard"]) + 1, mode="nearest")
        case, weight, dyn = classify(store.centroids(), fr, p, Dmin, weight_img)
        case_counts += np.bincount(case, minlength=4)
        obs = Observation(t, len(cache), case, weight, dyn, is_new, hits_static, hits_dyn, fr)
        acc_now = np.asarray(R.update(obs), bool)
        if p["causal"]:
            entered = acc_now & ~accepted
            accept_frame[entered] = t
        accepted = acc_now.copy()
        t_total += time.perf_counter() - t0
        if verbose and (t % 20 == 0 or t == len(cache) - 1):
            print(f"  [{cache.name}] frame {t:3d}/{len(cache)}  voxels={n:,}  in map={accepted.sum():,}"
                  f"  ({t_total / (t + 1) * 1000:.0f} ms/frame)", flush=True)

    fin = R.finalize(obs)
    if fin is not None:
        fin = np.asarray(fin, bool)
        if p["causal"]:
            accept_frame[fin & ~accepted] = len(cache) - 1
        accepted = fin
    if not p["causal"]:
        accept_frame[:] = -1
        accept_frame[accepted] = len(cache) - 1

    xyz = store.centroids()
    out = dict(
        xyz=xyz.astype(np.float32),
        accept_frame=np.where(accepted | (accept_frame >= 0), accept_frame, -1).astype(np.int32),
        first_seen_frame=store.first_seen.astype(np.int32),
        final_state=accepted.astype(np.int8),
        voxel_size=np.float32(p["voxel_size"]),
        voxel_key=store.keys,
        n_points=store.cnt.astype(np.int32),
        **{k: np.asarray(v) for k, v in R.extra_log().items()},
    )
    info = dict(sequence=canon(cache.name), cache_dir=os.path.abspath(cache_dir),
                sim3=os.path.abspath(cache.sim3_path), sim3_scale=cache.sim3_scale, K=cache.K[0].tolist(), rule=R.name, n_frames=len(cache), n_voxels=int(len(store)),
                n_in_map=int(accepted.sum()), s_per_frame=t_total / len(cache), conf_ref=conf_ref,
                case_fraction={nm: float(c) for nm, c in
                               zip(["unobserved", "visible", "occluded", "seen_through"],
                                   case_counts / max(case_counts.sum(), 1))},
                fusion=p, rule_params=R.params)
    if out_dir:
        write_outputs(out_dir, out, store.colors()[accepted] if store.rgb.any() else None, info)
    return out, info


def write_ply(path, P, colors=None):
    P = np.asarray(P, np.float32)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(P)}",
              "property float x", "property float y", "property float z"]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    arr = np.empty(len(P), dtype=fields)
    arr["x"], arr["y"], arr["z"] = P.T
    if colors is not None:
        arr["red"], arr["green"], arr["blue"] = np.asarray(colors, np.uint8).T
    with open(path, "wb") as f:
        f.write(("\n".join(header + ["end_header"]) + "\n").encode("ascii"))
        f.write(arr.tobytes())


def write_outputs(out_dir, out, colors, info):
    os.makedirs(out_dir, exist_ok=True)
    acc = out["final_state"] == 1
    write_ply(os.path.join(out_dir, "static.ply"), out["xyz"][acc], colors)
    np.savez_compressed(os.path.join(out_dir, "accept_log.npz"), **out)
    with open(os.path.join(out_dir, "runtime.json"), "w") as f:
        json.dump({"s_per_frame": info["s_per_frame"]}, f)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", help="one cache folder")
    ap.add_argument("--cache-root", help="folder of cache folders (with --seqs)")
    ap.add_argument("--seqs", nargs="*", help="sequence names, 'rgbd_bonn_' prefix optional")
    ap.add_argument("--config", help="JSON: {rule, method, fusion:{...}, rule_params:{...}}")
    ap.add_argument("--rule", help="override the rule name")
    ap.add_argument("--method", help="results/<method>/ name (default: config 'method' or rule)")
    ap.add_argument("--out", help="output folder for a single --cache")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--sim3-root", help="folder of scan-frame sim3 fits (overrides the cache's sim3.json)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override params, e.g. --set theta=4 alpha=0.05 use_dynmask=false")
    a = ap.parse_args()

    cfg = json.load(open(a.config)) if a.config else {}
    rule = a.rule or cfg.get("rule", "ours")
    method = a.method or cfg.get("method", rule)
    fp, rp = dict(cfg.get("fusion", {})), dict(cfg.get("rule_params", {}))
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v.lower() if v.lower() in ("true", "false", "null") else v)
        except json.JSONDecodeError:
            pass  # plain string
        (fp if k in FUSION_DEFAULTS else rp)[k] = v
    if a.sim3_root:
        fp["sim3_root"] = a.sim3_root
    params = dict(fusion=fp, rule_params=rp)

    if a.cache:
        jobs = [(a.cache, a.out or os.path.join(a.results_root, method, canon(a.cache)))]
    else:
        seqs = a.seqs or sorted(d for d in os.listdir(a.cache_root)
                                if os.path.isdir(os.path.join(a.cache_root, d)))
        # results/ always use rgbd_bonn_<seq> so they match Role C's gt/<seq>.npz
        jobs = [(cache_dir_for(a.cache_root, s), os.path.join(a.results_root, method, canon(s))) for s in seqs]
    for cdir, odir in jobs:
        print(f"{method}: {cdir} -> {odir}")
        _, info = fuse(cdir, rule, params, odir)
        print(f"  done: {info['n_in_map']:,} voxels in map, {info['s_per_frame'] * 1000:.0f} ms/frame, "
              f"cases {json.dumps({k: round(v, 3) for k, v in info['case_fraction'].items()})}")


if __name__ == "__main__":
    main()
