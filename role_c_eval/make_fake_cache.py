"""Stand-in cache for Roles B and D, so they can build before MonST3R outputs exist.

Writes the shared cache format from the dataset's own SENSOR depth and
GROUND-TRUTH poses (already in the scan frame and in metres, so sim3.json is the
identity). With --gt it also writes an "oracle" dynamic mask: pixels whose 3D
point is far from the static scan.

    python make_fake_cache.py --seq data/rgbd_bonn_balloon --gt data/gt_scan_1cm.npy \
        --out cache_fake/bonn/rgbd_bonn_balloon --start 30 --num 110
"""
import argparse
import os
import shutil

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from eval3d.io import BonnSequence, save_json, save_poses_txt
from eval3d.visibility import dynamic_mask


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt", default=None, help="scan .npy; enables the oracle dynamic mask")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--num", type=int, default=None)
    ap.add_argument("--convention", default="bonn_official")
    ap.add_argument("--depth-scale", type=float, default=5000.0)
    ap.add_argument("--fix", default=None, help="fix.json from diagnose_alignment.py (only if it said so)")
    a = ap.parse_args()

    seq = BonnSequence(a.seq, depth_scale=a.depth_scale, convention=a.convention, fix=a.fix)
    idx = seq.select(None, a.start, a.stride, a.num)
    tree = cKDTree(np.load(a.gt).astype(np.float64)) if a.gt else None
    os.makedirs(a.out, exist_ok=True)
    poses, ids = [], []
    for t, i in enumerate(idx):
        D = seq.depth(i).astype(np.float32)
        T = seq.pose_scan(i)
        np.save(os.path.join(a.out, f"depth_{t:04d}.npy"), D)
        np.save(os.path.join(a.out, f"conf_{t:04d}.npy"), (D > 0).astype(np.float32))
        m = dynamic_mask(D, T, seq.K, tree) if tree is not None else np.zeros(D.shape, bool)
        Image.fromarray((m * 255).astype(np.uint8)).save(os.path.join(a.out, f"dynmask_{t:04d}.png"))
        if os.path.exists(seq.rgb_path(i)):
            shutil.copy(seq.rgb_path(i), os.path.join(a.out, f"rgb_{t:04d}.png"))
        poses.append(T)
        ids.append(f"{seq.rgb_ts[i]:.6f}")
    save_poses_txt(os.path.join(a.out, "poses.txt"), np.stack(poses))
    np.save(os.path.join(a.out, "intrinsics.npy"), np.tile(seq.K, (len(idx), 1, 1)))
    with open(os.path.join(a.out, "frame_ids.txt"), "w") as f:
        f.write("\n".join(ids) + "\n")
    save_json(os.path.join(a.out, "sim3.json"),
              dict(scale=1.0, R=np.eye(3), t=np.zeros(3), note="fake cache: already in scan frame"))
    print(f"wrote {len(idx)} frames to {a.out}")


if __name__ == "__main__":
    main()
