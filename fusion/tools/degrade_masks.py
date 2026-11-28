"""Make a copy of a cache with WORSE dynamic masks, to test robustness before MonST3R
outputs exist (the fake cache's oracle masks are perfect, which flatters native masking).

    python -m fusion.tools.degrade_masks --src cache_fake/bonn/rgbd_bonn_balloon \
        --dst cache_noisy/bonn/rgbd_bonn_balloon --p-drop 0.3 --erode 5 --seed 0

Per frame: with probability p_drop the mask is emptied (detector missed everything),
otherwise it is eroded by `erode` pixels (boundaries missed). Everything else is symlinked.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--p-drop", type=float, default=0.3)
    ap.add_argument("--erode", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.dst, exist_ok=True)
    dropped = []
    for f in sorted(os.listdir(a.src)):
        s, d = os.path.abspath(os.path.join(a.src, f)), os.path.join(a.dst, f)
        if os.path.lexists(d):
            os.remove(d)
        if f.startswith("dynmask_"):
            m = np.asarray(Image.open(s)) > 127
            if rng.random() < a.p_drop:
                m[:] = False
                dropped.append(f)
            elif a.erode > 0:
                m = binary_erosion(m, iterations=a.erode)
            Image.fromarray(m.astype(np.uint8) * 255).save(d)
        else:
            os.symlink(s, d)
    with open(os.path.join(a.dst, "degrade.json"), "w") as fh:
        json.dump(dict(vars(a), dropped=dropped), fh, indent=1)
    print(f"{a.dst}: {len(dropped)} masks dropped")


if __name__ == "__main__":
    main()
