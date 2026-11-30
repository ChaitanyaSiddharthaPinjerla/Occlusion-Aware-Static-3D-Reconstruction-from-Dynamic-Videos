"""Pick each baseline's setting from sweep CSVs, using ONLY the tuning sequences (the same ones
ours is tuned on), and write the frozen baseline config.

Selection rule: the same rule ours was frozen with (fusion/configs/ours.json "note"), fixed in advance:
  1. feasible = completion ratio >= 90 and revealed recall >= 90 on EVERY tuning sequence;
  2. among feasible settings, rank by mean contamination (5 cm); within 0.5 pt of the best, take the
     largest worst-case completion ratio; remaining ties: lower mean contamination, then the
     setting listed first in the grid (deterministic);
  3. if no setting is feasible, take the one with the highest worst-case completion ratio
     (ties: lower mean contamination).

    python -m baselines.tune --csv "sweeps/real_*.csv" --tune-seqs balloon moving_obstructing_box \
        --base-config baselines/configs/baselines.json --out baselines/configs/baselines_frozen.json
"""
import argparse
import copy
import glob
import json

import pandas as pd

from fusion.cache import canon
from fusion.fuse import FUSION_DEFAULTS

from .run import METHODS, SPECIAL

FLOOR_CR, FLOOR_REV, BAND = 90.0, 90.0, 0.5
RULE_TEXT = ("completion >= 90 and revealed recall >= 90 on both tuning sequences; rank by mean "
             "contamination; within 0.5 pt of the best take the largest worst-case completion; if no "
             "setting clears the floors, take the largest worst-case completion (same rule as ours.json)")


def select(d, n_seqs):
    """d: rows of one method on the tuning sequences. Returns (summary table sorted best-first, feasible?)."""
    g = d.groupby("params", sort=False).agg(
        contam=("contamination", "mean"), CR=("completion_ratio", "mean"), CR_min=("completion_ratio", "min"),
        rev=("revealed_recall", "mean"), rev_min=("revealed_recall", "min"),
        delay_med=("recovery_delay_median_frames", "mean"), n=("seq", "nunique")).reset_index()
    g = g[g.n == n_seqs].copy()
    g["order"] = range(len(g))
    g["feasible"] = (g.CR_min >= FLOOR_CR) & (g.rev_min >= FLOOR_REV) & g.contam.notna()
    f = g[g.feasible]
    if len(f):
        best_c = f.contam.min()
        band = f[f.contam <= best_c + BAND].sort_values(["CR_min", "contam", "order"], ascending=[False, True, True])
        rest = g.drop(band.index).sort_values(["feasible", "contam"], ascending=[False, True])
        return pd.concat([band, rest]), True
    return g.sort_values(["CR_min", "contam", "order"], ascending=[False, True, True]), False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--tune-seqs", nargs="+", required=True)
    ap.add_argument("--base-config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    files = sorted(f for pat in a.csv for f in glob.glob(pat))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    seqs = [canon(s) for s in a.tune_seqs]
    df = df[df.seq.isin(seqs)]
    cfg = json.load(open(a.base_config))
    frozen = copy.deepcopy(cfg)
    frozen["note"] = (f"FROZEN baseline settings, selected by baselines.tune on {', '.join(seqs)}. "
                      f"Rule: {RULE_TEXT}. Sweep CSVs: {', '.join(files)}")
    cols = ["params", "feasible", "contam", "CR", "CR_min", "rev", "rev_min", "delay_med"]
    for m in METHODS:
        d = df[df.method == m]
        if d.empty:
            continue
        g, feasible = select(d, len(seqs))
        print(f"\n{m}: {int(g.feasible.sum())} of {len(g)} settings clear the floors"
              f"{'' if feasible else ' -> fallback: highest worst-case completion'}")
        with pd.option_context("display.width", 200, "display.max_colwidth", 70):
            print(g[cols].head(8).round(2).to_string(index=False))
        top = g.iloc[0]
        best = json.loads(top.params)
        mc = frozen["methods"][m]
        for k, v in best.items():
            if k in SPECIAL:
                mc[k] = v
            elif k in FUSION_DEFAULTS:
                mc.setdefault("fusion", {})[k] = v
            else:
                mc.setdefault("rule_params", {})[k] = v
        mc["selected_by"] = dict(feasible=bool(top.feasible), contam=round(float(top.contam), 2),
                                 CR=round(float(top.CR), 2), CR_min=round(float(top.CR_min), 2),
                                 rev=round(float(top.rev), 2), rev_min=round(float(top.rev_min), 2),
                                 n_settings=int(len(g)), n_feasible=int(g.feasible.sum()))
    json.dump(frozen, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
