"""Run the three Role D baselines through the shared fusion module.

    # all three baselines, frozen config, every sequence in a cache root -> results/<method>/<seq>/
    python -m baselines.run --cache-root cache/bonn --results-root results \
        --eval-code role_c --gt-dir role_c/gt

    # one method, parameter overrides, custom output name (sweeps / ablations use this)
    python -m baselines.run --methods temporal_voting --set k=8 --name temporal_voting_k8 ...

Writes results/<name>/<seq>/{static.ply, accept_log.npz, runtime.json, config.json} in exactly
the format of fusion.fuse (and metrics.json too when --eval-code/--gt-dir are given).

Fusion parameters (voxel size, tolerances, ...) come from the `fusion` block of
--fusion-config (default fusion/configs/ours.json), so baselines and ours share everything
except the admission rule. Extra knobs handled here, not by the rule:
    conf_rel     confidence threshold, as a multiple of the per-sequence median confidence
                 (fusion conf_min = conf_rel * median); MonST3R confidence is unnormalised
    mask_w, mask_r   mask_aggregation 2D stage: temporal window +-w frames, dilation r px
"""
import argparse
import contextlib
import copy
import json
import os
import sys
import time

import numpy as np

from fusion.cache import Cache
from fusion.fuse import FUSION_DEFAULTS, fuse, pack_keys, unpack_keys, write_outputs

from . import rules  # noqa: F401  (registers the baseline rules)
from .mask_agg import aggregated_masks

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SPECIAL = {"conf_rel", "mask_w", "mask_r"}
METHODS = ["native_masking", "temporal_voting", "mask_aggregation"]


def load_config(path):
    cfg = json.load(open(path))
    fpath = cfg.get("fusion_from")
    base_fusion = {}
    if fpath:
        fpath = fpath if os.path.isabs(fpath) else os.path.join(REPO, fpath)
        base_fusion = json.load(open(fpath)).get("fusion", {})
    for m in cfg["methods"].values():
        m["fusion"] = {**base_fusion, **m.get("fusion", {})}
    return cfg


def apply_overrides(mcfg, sets):
    mcfg = copy.deepcopy(mcfg)
    for kv in sets:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v.lower() if v.lower() in ("true", "false", "null") else v)
        except json.JSONDecodeError:
            pass
        if k in SPECIAL:
            mcfg[k] = v
        elif k in FUSION_DEFAULTS:
            mcfg["fusion"][k] = v
        else:
            mcfg.setdefault("rule_params", {})[k] = v
    return mcfg


def dilate_keys(keys, r):
    if r <= 0 or len(keys) == 0:
        return keys
    ijk = unpack_keys(keys)
    rng = np.arange(-r, r + 1)
    off = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), -1).reshape(-1, 3)
    return np.unique(np.concatenate([pack_keys(ijk + o) for o in off]))


def decide_mask_aggregation(out, rp):
    """Offline 3D stage: voxels judged dynamic over the whole video, grown by `dilate` voxels,
    are removed from the static map."""
    n_stat, n_dyn = out["n_stat"], out["n_dyn"]
    tot = np.maximum(n_stat + n_dyn, 1)
    dyn = (n_dyn > 0) & (n_dyn >= float(rp.get("dyn_frac", 0.0)) * tot)
    bad = dilate_keys(out["voxel_key"][dyn], int(rp.get("dilate", 1)))
    return (n_stat >= int(rp.get("min_static", 1))) & ~np.isin(out["voxel_key"], bad)


def run_one(cache_dir, method, mcfg, out_dir, derived_root=None, verbose=False):
    fp = dict(mcfg.get("fusion", {}))
    rp = dict(mcfg.get("rule_params", {}))
    extra_spf = 0.0
    ctx = contextlib.nullcontext(0.0)
    if method == "mask_aggregation":
        fp["dyn_candidates"] = True   # dynamic pixels must reach the voxels to be aggregated
        w, r = int(mcfg.get("mask_w", 2)), int(mcfg.get("mask_r", 5))
        if w > 0 or r > 0:
            ctx = aggregated_masks(cache_dir, w, r)
    conf_rel = float(mcfg.get("conf_rel", 0.0))
    if conf_rel > 0:
        fp["conf_min"] = conf_rel * Cache(cache_dir).conf_median()

    t0 = time.perf_counter()
    with ctx as extra_spf:
        out, info = fuse(cache_dir, mcfg.get("rule", method), dict(fusion=fp, rule_params=rp), None,
                         verbose=verbose)
    if method == "mask_aggregation":
        t1 = time.perf_counter()
        keep = decide_mask_aggregation(out, rp)
        out["final_state"] = keep.astype(np.int8)
        out["accept_frame"] = np.where(keep, info["n_frames"] - 1, -1).astype(np.int32)  # offline
        info["s_per_frame"] += (time.perf_counter() - t1) / info["n_frames"]
        info["n_in_map"] = int(keep.sum())
    info["s_per_frame"] += extra_spf
    info.update(method=os.path.basename(os.path.dirname(os.path.normpath(out_dir))), baseline=method,
                conf_rel=conf_rel, mask_w=mcfg.get("mask_w"), mask_r=mcfg.get("mask_r"),
                cache=os.path.abspath(cache_dir), wall_s=time.perf_counter() - t0)
    write_outputs(out_dir, out, None, info)
    return out, info


def canon(seq):
    """Sequence name used for results/, GT and CSVs: rgbd_bonn_<seq>."""
    seq = os.path.basename(os.path.normpath(seq))
    return seq if seq.startswith("rgbd_") else "rgbd_bonn_" + seq


def cache_dir_for(cache_root, seq):
    """Cache folder of a sequence; accepts both `balloon/` (Role A) and `rgbd_bonn_balloon/` (fake cache)."""
    for d in (seq, canon(seq), canon(seq).replace("rgbd_bonn_", "", 1)):
        if os.path.isdir(os.path.join(cache_root, d)):
            return os.path.join(cache_root, d)
    raise FileNotFoundError(f"no cache folder for {seq} in {cache_root}")


def evaluate(out_dir, seq, eval_code, gt_dir):
    if eval_code not in sys.path:
        sys.path.insert(0, eval_code)
    from evaluate import run_one as eval_one  # Role C's scorer
    gt = os.path.join(gt_dir, seq + ".npz")
    if not os.path.exists(gt):
        return None
    return eval_one(os.path.join(out_dir, "static.ply"), gt, os.path.join(out_dir, "metrics.json"),
                    os.path.join(out_dir, "accept_log.npz"),
                    runtime_json=os.path.join(out_dir, "runtime.json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", help="one cache folder")
    ap.add_argument("--cache-root", help="folder of cache folders")
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--config", default=os.path.join(HERE, "configs", "baselines.json"))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--name", help="results/<name>/ (default: the method name)")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--eval-code", help="Role C toolkit folder (evaluate.py); scores each run")
    ap.add_argument("--gt-dir")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.cache:
        caches = [a.cache]
    else:
        seqs = a.seqs or sorted(d for d in os.listdir(a.cache_root) if not d.startswith("."))
        caches = [cache_dir_for(a.cache_root, s) for s in seqs]
    for method in a.methods:
        mcfg = apply_overrides(cfg["methods"][method], a.set)
        name = a.name or method
        for c in caches:
            seq = canon(c)
            od = os.path.join(a.results_root, name, seq)
            _, info = run_one(c, method, mcfg, od)
            msg = f"{name:>24s} {seq:<36s} in map={info['n_in_map']:>8,}  {info['s_per_frame'] * 1000:5.0f} ms/fr"
            if a.eval_code and a.gt_dir:
                m = evaluate(od, seq, a.eval_code, a.gt_dir)
                if m:
                    msg += (f"  acc={m['accuracy_cm']:.2f} CR={m['completion_ratio']:.1f}"
                            f" contam={m['contamination']:.1f} rev={m['revealed_recall']:.1f}"
                            f" delay={m.get('recovery_delay_frames', float('nan')):.1f}")
            print(msg, flush=True)


if __name__ == "__main__":
    main()
