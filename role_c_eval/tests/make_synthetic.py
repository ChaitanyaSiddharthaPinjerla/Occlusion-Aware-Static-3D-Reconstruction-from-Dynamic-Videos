"""Synthetic Bonn-style sequence with a known answer, for testing the toolkit.

Room 4 x 4 x 2.5 m, a static pillar, and a 'person' box that stands in front of
the far wall for the first 40% of frames, then walks to the right. The camera
slides left-to-right looking at the far wall. Depth is exact ray casting
(+3 mm noise) saved like Bonn (uint16 PNG, metres x 5000). Poses are written
directly in the scan frame, so the right convention here is 'raw'.
"""
import argparse
import os

import numpy as np
from PIL import Image

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval3d.geometry import BONN_K, mats_to_tum  # noqa: E402

ROOM = (np.zeros(3), np.array([4.0, 4.0, 2.5]))
PILLAR = (np.array([0.9, 2.0, 0.0]), np.array([1.2, 2.3, 2.5]))
H, W = 480, 640


def person_box(t, n):
    f = t / max(n - 1, 1)
    x = 2.0 if f < 0.4 else (2.0 + (min(f, 0.6) - 0.4) / 0.2 * 1.7)
    c = np.array([x, 2.6, 0.9])
    h = np.array([0.25, 0.15, 0.9])
    return c - h, c + h


def camera(t, n):
    f = t / max(n - 1, 1)
    pos = np.array([0.8 + 2.4 * f, 0.4, 1.4])
    yaw = 0.15 * np.sin(2 * np.pi * f)          # small left-right turn
    fwd = np.array([np.sin(yaw), np.cos(yaw), 0.0])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    down = np.cross(fwd, right)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, fwd, pos
    return T


def box_hit(o, d, lo, hi):
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - o) / d, (hi - o) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tmax >= tmin) & (tmin > 1e-6)
    return np.where(hit, tmin, np.inf)


def render(T, boxes):
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - BONN_K[0, 2]) / BONN_K[0, 0], (v - BONN_K[1, 2]) / BONN_K[1, 1],
                     np.ones_like(u, float)], -1).reshape(-1, 3)
    d = rays @ T[:3, :3].T            # camera-z component of each ray = 1 -> t is depth
    o = T[:3, 3]
    lo, hi = ROOM
    with np.errstate(divide="ignore", invalid="ignore"):
        tw = np.where(d > 0, (hi - o) / d, np.where(d < 0, (lo - o) / d, np.inf))
    depth = tw.min(1)
    for b in boxes:
        depth = np.minimum(depth, box_hit(o, d, *b))
    return depth.reshape(H, W)


def sample_box_surface(lo, hi, step, faces=("x0", "x1", "y0", "y1", "z0", "z1")):
    pts = []
    for ax in range(3):
        a1, a2 = [i for i in range(3) if i != ax]
        g1 = np.arange(lo[a1], hi[a1] + 1e-9, step)
        g2 = np.arange(lo[a2], hi[a2] + 1e-9, step)
        A, B = np.meshgrid(g1, g2, indexing="ij")
        for side, val in (("0", lo[ax]), ("1", hi[ax])):
            if "xyz"[ax] + side not in faces:
                continue
            P = np.zeros((A.size, 3))
            P[:, ax], P[:, a1], P[:, a2] = val, A.ravel(), B.ravel()
            pts.append(P)
    return np.concatenate(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=60)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    root = a.out
    os.makedirs(os.path.join(root, "rgb"), exist_ok=True)
    os.makedirs(os.path.join(root, "depth"), exist_ok=True)
    rgb_lines, depth_lines, gt_lines = [], [], []
    for t in range(a.frames):
        ts = 1000.0 + t / 30.0
        T = camera(t, a.frames)
        D = render(T, [PILLAR, person_box(t, a.frames)])
        D = D + rng.normal(0, 0.003, D.shape)
        png = np.clip(D * 5000, 0, 65535).astype(np.uint16)
        name = f"{ts:.6f}.png"
        Image.fromarray(png).save(os.path.join(root, "depth", name))
        Image.fromarray(np.full((H, W, 3), 128, np.uint8)).save(os.path.join(root, "rgb", name))
        rgb_lines.append(f"{ts:.6f} rgb/{name}")
        depth_lines.append(f"{ts:.6f} depth/{name}")
        q = mats_to_tum(T[None])[0]
        gt_lines.append(f"{ts:.6f} " + " ".join(f"{x:.8f}" for x in q))
    for fn, lines in (("rgb.txt", rgb_lines), ("depth.txt", depth_lines), ("groundtruth.txt", gt_lines)):
        with open(os.path.join(root, fn), "w") as f:
            f.write("# synthetic\n" + "\n".join(lines) + "\n")
    scan = np.concatenate([sample_box_surface(*ROOM, 0.01),
                           sample_box_surface(*PILLAR, 0.01, faces=("x0", "x1", "y0", "y1"))])
    np.save(os.path.join(os.path.dirname(root.rstrip("/")), "gt_scan_synthetic.npy"), scan.astype(np.float32))
    print(f"wrote {a.frames} frames to {root}; scan has {len(scan):,} points")


if __name__ == "__main__":
    main()
