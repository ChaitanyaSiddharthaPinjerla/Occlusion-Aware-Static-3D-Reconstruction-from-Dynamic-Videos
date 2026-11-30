"""Step 1: shrink the Bonn laser scan once, so every later step loads in seconds.

The subsampled section is ~55M points in ASCII PLY (~676 MB zipped). This reads
it in chunks and voxel-downsamples it to 1 cm.

    python prepare_gt.py --ply data/rgbd_bonn_groundtruth_1mm_section.ply \
                         --voxel 0.01 --out data/gt_scan_1cm.npy
"""
import argparse
import time

import numpy as np

from eval3d.geometry import voxel_downsample
from eval3d.io import iter_ply_xyz, write_ply


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--voxel", type=float, default=0.01, help="metres (default 1 cm)")
    ap.add_argument("--out", required=True, help=".npy output")
    ap.add_argument("--chunk", type=int, default=5_000_000)
    ap.add_argument("--save-ply", action="store_true", help="also write a .ply for viewing")
    a = ap.parse_args()

    t0, parts, n = time.time(), [], 0
    for c in iter_ply_xyz(a.ply, chunk=a.chunk):
        n += len(c)
        parts.append(voxel_downsample(c, a.voxel))
        print(f"read {n / 1e6:.1f}M points ({time.time() - t0:.0f}s)", flush=True)
    G = voxel_downsample(np.concatenate(parts), a.voxel).astype(np.float32)
    np.save(a.out, G)
    lo, hi = G.min(0), G.max(0)
    print(f"saved {len(G):,} points to {a.out}")
    print(f"bounding box min {np.round(lo, 2)}  max {np.round(hi, 2)}  (metres)")
    if a.save_ply:
        write_ply(a.out.replace(".npy", ".ply"), G)


if __name__ == "__main__":
    main()
