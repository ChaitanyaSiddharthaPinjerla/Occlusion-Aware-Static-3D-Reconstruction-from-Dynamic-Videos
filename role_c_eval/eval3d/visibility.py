"""Which ground-truth points the camera saw (G_obs), and which were revealed (R).

For every frame we project every ground-truth scan point with the GROUND-TRUTH
pose and compare its depth z with the SENSOR depth d at that pixel:

    |z - d| < tol       -> VISIBLE       (the sensor sees this surface)
    d < z - tol         -> OCCLUDED      (something is in front of it)
    otherwise / no d    -> no information

An occluded point is "hidden by a moving object" when the thing in front of it
(the sensor point at that pixel) is NOT part of the static scan: its distance
to the nearest scan point is larger than `dyn_dist`. Being hidden behind a static
pillar therefore never counts.

    G_obs = points VISIBLE in >= min_visible frames
    R     = points in G_obs that were hidden by a moving object in >= min_hidden
            frames BEFORE their first visible frame
    first_visible[q] = index (into the evaluated frame list) of q's first VISIBLE frame
"""
import time

import numpy as np
from scipy.spatial import cKDTree

from .geometry import backproject_pixels, project, transform


def compute_visibility(G, seq, frame_idx, tol_abs=0.05, tol_rel=0.02, dyn_dist=0.10,
                       min_visible=1, min_hidden=3, max_depth=6.0, tree=None, log=print):
    G = np.asarray(G, dtype=np.float64)
    tree = tree if tree is not None else cKDTree(G)
    N, K, H, W = len(G), seq.K, seq.H, seq.W
    n_visible = np.zeros(N, np.int32)
    first_visible = np.full(N, -1, np.int32)
    hidden_before = np.zeros(N, np.int32)       # dynamic-occluded frames before first visible
    first_hidden = np.full(N, -1, np.int32)
    t0 = time.time()
    for t, fi in enumerate(frame_idx):
        D = seq.depth(fi)
        T = seq.pose_scan(fi)
        u, v, z, ok = project(G, T, K, H, W)
        idx = np.flatnonzero(ok)
        d = D[v[idx], u[idx]].astype(np.float64)
        good = (d > 0.1) & (d < max_depth)
        idx, d = idx[good], d[good]
        zz = z[idx]
        tol = np.maximum(tol_abs, tol_rel * zz)

        vis = np.abs(zz - d) < tol
        vi = idx[vis]
        n_visible[vi] += 1
        new = vi[first_visible[vi] < 0]
        first_visible[new] = t

        occ = d < zz - tol
        oi = idx[occ]
        if len(oi):
            pix = v[oi] * W + u[oi]
            upix, inv = np.unique(pix, return_inverse=True)
            pu, pv = upix % W, upix // W
            pd = D[pv, pu].astype(np.float64)
            occluder = transform(T, backproject_pixels(pd, pu.astype(np.float64), pv.astype(np.float64), K))
            dist, _ = tree.query(occluder, k=1, distance_upper_bound=dyn_dist * 1.01, workers=-1)
            dyn = (dist > dyn_dist)[inv]
            di = oi[dyn]
            di = di[first_visible[di] < 0]
            hidden_before[di] += 1
            fh = di[first_hidden[di] < 0]
            first_hidden[fh] = t
        if log and (t % 20 == 0 or t == len(frame_idx) - 1):
            log(f"  frame {t + 1}/{len(frame_idx)}  seen so far: {(n_visible > 0).mean() * 100:.1f}%  "
                f"({time.time() - t0:.0f}s)")
    observed = n_visible >= min_visible
    revealed = observed & (hidden_before >= min_hidden)
    return dict(observed=observed, revealed=revealed, first_visible=first_visible,
                n_visible=n_visible, hidden_before=hidden_before, first_hidden=first_hidden)


def dynamic_mask(D, T_c2w, K, tree, dyn_dist=0.10, max_depth=6.0):
    """Oracle per-pixel dynamic mask: sensor points farther than dyn_dist from the static scan."""
    H, W = D.shape
    v, u = np.mgrid[0:H, 0:W]
    d = D.astype(np.float64)
    ok = (d > 0.1) & (d < max_depth)
    P = transform(T_c2w, backproject_pixels(d[ok], u[ok].astype(float), v[ok].astype(float), K))
    dist, _ = tree.query(P, k=1, distance_upper_bound=dyn_dist * 1.01, workers=-1)
    m = np.zeros((H, W), bool)
    m[ok] = dist > dyn_dist
    return m
