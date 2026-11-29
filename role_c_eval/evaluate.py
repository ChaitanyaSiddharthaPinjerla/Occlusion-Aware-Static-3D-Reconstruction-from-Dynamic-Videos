"""Step 5: score reconstructions -> metrics.json.

Single run:
    python evaluate.py --pred results/ours/rgbd_bonn_balloon/static.ply \
        --accept-log results/ours/rgbd_bonn_balloon/accept_log.npz \
        --gt gt/rgbd_bonn_balloon.npz --out results/ours/rgbd_bonn_balloon/metrics.json

Everything at once (expects results/<method>/<seq>/static.ply and gt/<seq>.npz):
    python evaluate.py --results-root results --gt-dir gt

static.ply must already be in the scan frame (metres). If it is still in
MonST3R's frame, pass --sim3 cache/.../sim3.json and it is moved first.
Optional results/<method>/<seq>/runtime.json {"s_per_frame": 0.12} is copied in.
"""
import argparse
import glob
import json
import os

import numpy as np

from eval3d.geometry import transform, sim3_matrix
from eval3d.io import load_points, load_sim3, save_json
from eval3d.metrics import evaluate_points


def run_one(pred, gt_path, out, accept=None, sim3=None, tau=0.05, runtime_json=None, extra_taus=(0.05, 0.10, 0.20)):
    P = load_points(pred)
    if sim3:
        P = transform(sim3_matrix(*load_sim3(sim3)), P)
    gt = np.load(gt_path)
    log = dict(np.load(accept)) if accept and os.path.exists(accept) else None
    rt = None
    if runtime_json and os.path.exists(runtime_json):
        rt = json.load(open(runtime_json)).get("s_per_frame")
    m = evaluate_points(P, gt, tau=tau, accept_log=log, runtime=rt, extra_taus=extra_taus)
    m["pred"] = pred
    save_json(out, m)
    return m


def fmt(m):
    keys = ["accuracy_cm", "completion_cm", "completion_ratio", "contamination",
            "revealed_recall", "recovery_delay_frames", "recovery_delay_median_frames", "contamination_10cm"]
    return "  ".join(f"{k}={m.get(k, float('nan')):.2f}" for k in keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred")
    ap.add_argument("--accept-log")
    ap.add_argument("--gt")
    ap.add_argument("--out")
    ap.add_argument("--sim3")
    ap.add_argument("--results-root")
    ap.add_argument("--gt-dir", default="gt")
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--extra-taus", default="0.05,0.10,0.20",
                    help="also report completion ratio / contamination / revealed recall at these (m)")
    a = ap.parse_args()
    xt = tuple(float(x) for x in a.extra_taus.split(",") if x)

    if a.results_root:
        for pred in sorted(glob.glob(os.path.join(a.results_root, "*", "*", "static.ply"))):
            d = os.path.dirname(pred)
            seq, method = os.path.basename(d), os.path.basename(os.path.dirname(d))
            gt = os.path.join(a.gt_dir, seq + ".npz")
            if not os.path.exists(gt):
                print(f"skip {method}/{seq}: no {gt}")
                continue
            m = run_one(pred, gt, os.path.join(d, "metrics.json"), os.path.join(d, "accept_log.npz"),
                        tau=a.tau, runtime_json=os.path.join(d, "runtime.json"), extra_taus=xt)
            print(f"{method:>16s} {seq:<32s} {fmt(m)}")
    else:
        if not (a.pred and a.gt and a.out):
            ap.error("give --pred --gt --out, or --results-root")
        m = run_one(a.pred, a.gt, a.out, a.accept_log, a.sim3, a.tau, extra_taus=xt)
        print(fmt(m))


if __name__ == "__main__":
    main()
