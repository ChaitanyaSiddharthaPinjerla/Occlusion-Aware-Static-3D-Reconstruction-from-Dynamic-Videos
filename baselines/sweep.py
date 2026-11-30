"""Parameter sweeps and ablation runs (any method: the three baselines or ours), scored with
Role C's evaluator, one CSV row per (run, sequence).

    # a grid (cartesian product) for one method
    python -m baselines.sweep --spec baselines/configs/sweeps.json --only temporal_voting \
        --cache-root cache/bonn --seqs balloon moving_obstructing_box \
        --out-root results_sweep --csv sweeps/tv.csv --eval-code role_c --gt-dir role_c/gt --workers 8

    # a list of named runs (the ablations)
    python -m baselines.sweep --spec ablations/ablations.json --cache-root cache/bonn \
        --out-root results --csv ablations/ablations.csv --eval-code role_c --gt-dir role_c/gt

Spec file: {"<group>": {"method": m, "base": {k: v}, "grid": {k: [v, ...]}}}   -> one run per grid point
        or {"<group>": {"method": m, "runs": {"<name>": {k: v}, ...}}}       -> named runs
Keys go where `baselines.run --set` would put them (fusion param, rule param, or conf_rel/mask_w/mask_r).
`--array-index i --array-size n` runs every n-th task, for SLURM job arrays.
"""
import argparse
import csv
import itertools
import json
import os
import sys
import traceback
from multiprocessing import Pool

from fusion.fuse import FUSION_DEFAULTS, fuse, write_outputs

from fusion.cache import cache_dir_for, canon

from .run import HERE, METHODS, REPO, apply_overrides, evaluate, load_config, run_one

METRIC_KEYS = ["accuracy_cm", "completion_cm", "completion_ratio", "contamination", "revealed_recall",
               "recovery_delay_frames", "recovery_delay_median_frames", "runtime_s_per_frame", "n_pred",
               "contamination_10cm", "completion_ratio_10cm", "contamination_20cm", "completion_ratio_20cm"]


def fmt_val(v):
    return f"{v:g}" if isinstance(v, float) else str(v).lower()


def expand(spec, only=None):
    runs = []
    for group, g in spec.items():
        if group.startswith("_") or (only and group not in only):
            continue
        if "runs" in g:
            for name, ov in g["runs"].items():
                runs.append(dict(group=group, name=name, method=g["method"], ov={**g.get("base", {}), **ov}))
        else:
            keys = list(g["grid"])
            for vals in itertools.product(*(g["grid"][k] for k in keys)):
                ov = {**g.get("base", {}), **dict(zip(keys, vals))}
                tag = "_".join(f"{k}{fmt_val(v)}" for k, v in zip(keys, vals))
                runs.append(dict(group=group, name=f"{group}__{tag}", method=g["method"], ov=ov))
    return runs


def run_ours(cache_dir, ov, out_dir, ours_config, sim3_root=None):
    cfg = json.load(open(ours_config))
    fp, rp = dict(cfg.get("fusion", {})), dict(cfg.get("rule_params", {}))
    if sim3_root:
        fp["sim3_root"] = sim3_root
    for k, v in ov.items():
        (fp if k in FUSION_DEFAULTS else rp)[k] = v
    out, info = fuse(cache_dir, cfg.get("rule", "ours"), dict(fusion=fp, rule_params=rp), out_dir, verbose=False)
    return info


def task(args):
    run, cache_dir, a = args
    seq = canon(cache_dir)
    od = os.path.join(a["out_root"], run["name"], seq)
    try:
        if not (a["skip_existing"] and os.path.exists(os.path.join(od, "metrics.json"))):
            if run["method"] in METHODS:
                cfg = load_config(a["config"])
                sets = [f"{k}={json.dumps(v)}" for k, v in run["ov"].items()]
                mcfg = apply_overrides(cfg["methods"][run["method"]], sets)
                if a["sim3_root"]:
                    mcfg["fusion"]["sim3_root"] = a["sim3_root"]
                run_one(cache_dir, run["method"], mcfg, od)
            else:
                run_ours(cache_dir, run["ov"], od, a["ours_config"], a["sim3_root"])
            cfg_info = json.load(open(os.path.join(od, "config.json")))
            if cfg_info.get("n_in_map", 1) == 0:   # empty map (e.g. conf threshold above every pixel)
                m = dict(n_pred=0, completion_ratio=0.0, revealed_recall=0.0)
                json.dump(m, open(os.path.join(od, "metrics.json"), "w"))
            else:
                m = evaluate(od, seq, a["eval_code"], a["gt_dir"]) if a["eval_code"] else None
            if a["light"] and m is not None:   # class scratch has a file-count limit
                for f in ("static.ply", "accept_log.npz", "runtime.json"):
                    p = os.path.join(od, f)
                    if os.path.exists(p):
                        os.remove(p)
        else:
            m = json.load(open(os.path.join(od, "metrics.json")))
    except Exception:
        traceback.print_exc()
        return None
    row = dict(group=run["group"], name=run["name"], method=run["method"], seq=seq,
               params=json.dumps(run["ov"], sort_keys=True))
    row.update({f"p_{k}": v for k, v in run["ov"].items()})
    if m:
        row.update({k: m.get(k) for k in METRIC_KEYS})
    def f(k):
        v = row.get(k)
        return float("nan") if v is None else float(v)
    print(f"{run['name']:>48s} {seq:<34s} CR={f('completion_ratio'):.1f} "
          f"contam={f('contamination'):.1f} rev={f('revealed_recall'):.1f}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--only", nargs="*", help="spec groups to run")
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--out-root", default="results_sweep")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "configs", "baselines.json"))
    ap.add_argument("--ours-config", default=os.path.join(REPO, "fusion", "configs", "ours.json"))
    ap.add_argument("--sim3-root", help="folder of scan-frame sim3 fits, e.g. alignment/sim3_bonnK (all methods)")
    ap.add_argument("--eval-code")
    ap.add_argument("--gt-dir")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--array-index", type=int, default=0)
    ap.add_argument("--array-size", type=int, default=1)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--light", action="store_true",
                    help="after scoring, keep only metrics.json + config.json (sweeps; saves files)")
    a = ap.parse_args()

    if a.eval_code:
        sys.path.insert(0, os.path.abspath(a.eval_code))
    seqs = a.seqs or sorted(d for d in os.listdir(a.cache_root)
                            if not d.startswith(".") and os.path.isdir(os.path.join(a.cache_root, d)))
    runs = expand(json.load(open(a.spec)), a.only)
    tasks = [(r, cache_dir_for(a.cache_root, s)) for r in runs for s in seqs]
    tasks = tasks[a.array_index::a.array_size]
    shared = dict(out_root=a.out_root, config=a.config, ours_config=a.ours_config,
                  eval_code=a.eval_code and os.path.abspath(a.eval_code), gt_dir=a.gt_dir,
                  skip_existing=a.skip_existing, light=a.light,
                  sim3_root=a.sim3_root and os.path.abspath(a.sim3_root))
    print(f"{len(runs)} runs x {len(seqs)} seqs -> {len(tasks)} tasks in this shard", flush=True)
    with Pool(a.workers) as pool:
        rows = [r for r in pool.imap_unordered(task, [(r, c, shared) for r, c in tasks]) if r]
    os.makedirs(os.path.dirname(os.path.abspath(a.csv)), exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (not k in ("group", "name", "method", "seq", "params"), k))
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {a.csv}")


if __name__ == "__main__":
    main()
