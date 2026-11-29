"""Print one line per results/<method>/<seq>/metrics.json (after Role C's evaluate.py),
plus '>10cm %': share of map points more than 10 cm from the scan (clear dynamic junk,
beyond the sensor-noise band that dominates 'contam%' on the fake cache).

    python -m fusion.tools.summarize --results-root ../data/results --gt-dir ../data/role_c/gt
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.spatial import cKDTree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--gt-dir", required=True)
    a = ap.parse_args()
    trees = {}
    print(f"{'method':24s} {'seq':12s} {'acc':>5s} {'comp%':>6s} {'contam%':>7s} {'>10cm%':>6s} "
          f"{'revrec':>6s} {'delay(med)':>10s} {'ms/fr':>5s}")
    paths = glob.glob(os.path.join(a.results_root, "*", "*", "metrics.json"))
    for m in sorted(paths, key=lambda p: (p.split(os.sep)[-2], p.split(os.sep)[-3])):
        d = os.path.dirname(m)
        seq, meth = os.path.basename(d), os.path.basename(os.path.dirname(d))
        M = json.load(open(m))
        rt = M.get("runtime_s_per_frame")
        if (rt is None or rt != rt) and os.path.exists(os.path.join(d, "runtime.json")):
            rt = json.load(open(os.path.join(d, "runtime.json"))).get("s_per_frame")   # fuse's own timing
        rt = float("nan") if rt is None else float(rt)
        if seq not in trees:
            trees[seq] = cKDTree(np.load(os.path.join(a.gt_dir, seq + ".npz"))["points"].astype(float))
        L = np.load(os.path.join(d, "accept_log.npz"))
        P = L["xyz"][L["final_state"] == 1].astype(float)
        dd, _ = trees[seq].query(P, workers=-1)
        print(f"{meth:24s} {seq.replace('rgbd_bonn_', '')[:12]:12s} {M['accuracy_cm']:5.2f} "
              f"{M['completion_ratio']:6.1f} {M['contamination']:7.1f} {100 * (dd > .1).mean():6.2f} "
              f"{M['revealed_recall']:6.1f} {M['recovery_delay_frames']:5.1f}"
              f"({M.get('recovery_delay_median_frames', float('nan')):.0f}) "
              f"{1000 * rt:5.0f}")


if __name__ == "__main__":
    main()
