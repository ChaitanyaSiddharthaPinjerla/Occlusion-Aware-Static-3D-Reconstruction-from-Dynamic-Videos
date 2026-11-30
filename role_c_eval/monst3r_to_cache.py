"""FOR ROLE A: convert a MonST3R demo.py output folder into the shared cache format.

MonST3R writes            ->  cache format
  frame_0000.npy (depth)      depth_0000.npy
  conf_0.npy                  conf_0000.npy
  dynamic_mask_0.png          dynmask_0000.png   (--mask enlarged: enlarged_dynamic_mask_0.png)
  frame_0000.png (rgb)        rgb_0000.png
  pred_traj.txt               poses.txt  (16 numbers per line, cam-to-world)
  pred_intrinsics.txt         intrinsics.npy (T,3,3)
                              frame_ids.txt (copied from monst3r_input)

WATCH OUT: MonST3R's pred_traj.txt is "index tx ty tz qw qx qy qz", i.e. the
quaternion is w-first. Standard TUM is x-first. Reading it the TUM way silently
rotates every camera. This script handles it.

    python monst3r_to_cache.py --monst3r-out demo_tmp/rgbd_bonn_balloon \
        --frame-ids monst3r_input/rgbd_bonn_balloon/frame_ids.txt \
        --out cache/bonn/rgbd_bonn_balloon
Then (Role C or A):
    python fit_sim3.py --cache cache/bonn/rgbd_bonn_balloon --seq data/rgbd_bonn_balloon \
        --fix fixes/rgbd_bonn_balloon.json
"""
import argparse
import os
import shutil

import numpy as np

from eval3d.geometry import quat_to_rot
from eval3d.io import save_poses_txt


def read_monst3r_traj(path):
    A = np.loadtxt(path, ndmin=2)
    t, qw, qx, qy, qz = A[:, 1:4], A[:, 4], A[:, 5], A[:, 6], A[:, 7]
    T = np.tile(np.eye(4), (len(A), 1, 1))
    T[:, :3, :3] = quat_to_rot(np.stack([qx, qy, qz, qw], 1))   # our helper takes x,y,z,w
    T[:, :3, 3] = t
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--monst3r-out", required=True)
    ap.add_argument("--frame-ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mask", choices=["plain", "enlarged"], default="enlarged")
    a = ap.parse_args()
    src, out = a.monst3r_out, a.out
    os.makedirs(out, exist_ok=True)

    T = read_monst3r_traj(os.path.join(src, "pred_traj.txt"))
    K = np.loadtxt(os.path.join(src, "pred_intrinsics.txt"), ndmin=2).reshape(-1, 3, 3)
    ids = [l.strip() for l in open(a.frame_ids) if l.strip()]
    n = len(T)
    if not (len(K) == n == len(ids)):
        raise SystemExit(f"count mismatch: {n} poses, {len(K)} intrinsics, {len(ids)} frame ids")

    for i in range(n):
        D = np.load(os.path.join(src, f"frame_{i:04d}.npy")).astype(np.float32)
        np.save(os.path.join(out, f"depth_{i:04d}.npy"), D)
        np.save(os.path.join(out, f"conf_{i:04d}.npy"),
                np.load(os.path.join(src, f"conf_{i}.npy")).astype(np.float32))
        m = os.path.join(src, f"{'enlarged_' if a.mask == 'enlarged' else ''}dynamic_mask_{i}.png")
        if not os.path.exists(m):
            m = os.path.join(src, f"dynamic_mask_{i}.png")
        shutil.copy(m, os.path.join(out, f"dynmask_{i:04d}.png"))
        rgb = os.path.join(src, f"frame_{i:04d}.png")
        if os.path.exists(rgb):
            shutil.copy(rgb, os.path.join(out, f"rgb_{i:04d}.png"))
        if i == 0:
            print(f"depth maps are {D.shape[1]}x{D.shape[0]}; intrinsics fx={K[0, 0, 0]:.1f} cx={K[0, 0, 2]:.1f}")
    save_poses_txt(os.path.join(out, "poses.txt"), T)
    np.save(os.path.join(out, "intrinsics.npy"), K)
    with open(os.path.join(out, "frame_ids.txt"), "w") as f:
        f.write("\n".join(ids) + "\n")
    print(f"converted {n} frames -> {out}  (next: fit_sim3.py to get sim3.json)")


if __name__ == "__main__":
    main()
