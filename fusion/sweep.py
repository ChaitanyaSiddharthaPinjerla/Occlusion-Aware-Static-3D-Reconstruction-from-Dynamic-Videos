"""Parameter sweep for tuning (run locally or as a Great Lakes CPU job; no GPU needed).

    python -m fusion.sweep --cache ../data/cache_fake_x/bonn/rgbd_bonn_balloon \
        --gt ../data/role_c/gt/rgbd_bonn_balloon.npz --eval-code ../data/role_c \
        --grid fusion/configs/grid_default.json --out ../data/sweeps/balloon.csv

grid JSON: {"config": "fusion/configs/ours.json", "base": {...flat params...}, "grid": {"theta": [2, 3, 5]}}
Each run's params = config's fusion + rule_params (if "config" is given), then "base", then the grid
values. Without "config", anything not in base/grid falls back to the code defaults (rules.py /
fuse.py), which are NOT the values in ours.json.
Every combination is fused and scored with Role C's evaluate_points (same code as evaluate.py).
Sequence-level runs are independent, so --array-index / --array-size split the grid for a SLURM array.
"""
import argparse
import csv
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

from .fuse import fuse

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

KEYS = ["accuracy_cm", "completion_cm", "completion_ratio", "contamination",
        "revealed_recall", "recovery_delay_frames", "runtime_s_per_frame"]


def _run(job):
    cache, gt_path, eval_code, rule, params = job
    if not params.get("sim3_root"):
        params = {k: v for k, v in params.items() if k != "sim3_root"}
    sys.path.insert(0, eval_code)
    from eval3d.metrics import evaluate_points
    out, info = fuse(cache, rule, params, out_dir=None, verbose=False)
    acc = out["final_state"] == 1
    m = evaluate_points(out["xyz"][acc].astype(np.float64), np.load(gt_path), accept_log=out,
                        runtime=info["s_per_frame"])
    keys = KEYS + [k for k in m if k.endswith(("_10cm", "_20cm")) or k == "recovery_delay_median_frames"]
    return {**params, **{k: m.get(k, float("nan")) for k in keys}, "n_in_map": int(acc.sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--eval-code", required=True, help="folder containing Role C's eval3d/")
    ap.add_argument("--grid", required=True)
    ap.add_argument("--rule", default="ours")
    ap.add_argument("--sim3-root", default=None, help="folder of scan-frame sim3 fits (see fuse.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--array-index", type=int, default=None)
    ap.add_argument("--array-size", type=int, default=None)
    a = ap.parse_args()

    g = json.load(open(a.grid))
    names = list(g["grid"])
    base = {}
    if g.get("config"):
        cp = g["config"] if os.path.isabs(g["config"]) else os.path.join(REPO, g["config"])
        cfg = json.load(open(cp))
        base.update(cfg.get("fusion", {}))
        base.update(cfg.get("rule_params", {}))
        if cfg.get("rule") and a.rule == "ours":
            a.rule = cfg["rule"]
        print(f"base config: {cp}")
    base.update(g.get("base", {}))
    if a.sim3_root:
        base["sim3_root"] = os.path.abspath(a.sim3_root)
    combos = [dict(base, **dict(zip(names, vals)))
              for vals in itertools.product(*(g["grid"][n] for n in names))]
    if a.array_index is not None:
        combos = combos[a.array_index::a.array_size]
        root, ext = os.path.splitext(a.out)
        a.out = f"{root}_{a.array_index:03d}{ext}"
    print(f"{len(combos)} configs on {os.path.basename(a.cache)} with {a.workers} workers")
    jobs = [(a.cache, a.gt, os.path.abspath(a.eval_code), a.rule, c) for c in combos]
    with Pool(a.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap(_run, jobs)):
            rows.append(r)
            print(f"[{i + 1}/{len(jobs)}] " + " ".join(f"{n}={r[n]}" for n in names) +
                  f" | contam={r['contamination']:.1f} comp={r['completion_ratio']:.1f} "
                  f"rev={r['revealed_recall']:.1f} delay={r['recovery_delay_frames']:.1f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
