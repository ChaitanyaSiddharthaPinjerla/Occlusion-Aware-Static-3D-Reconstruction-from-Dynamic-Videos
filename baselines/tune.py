"""Pick each baseline's setting from a sweep CSV, using ONLY the tuning sequences (the same ones
ours is tuned on), and write the frozen baseline config.

Criterion (stated in the report): mean over tuning sequences of the F-score of completion ratio
and precision (100 - contamination), both in %:   F = 2 * CR * (100 - C) / (CR + 100 - C).

    python -m baselines.tune --csv sweeps/*.csv --tune-seqs balloon moving_obstructing_box \
        --base-config baselines/configs/baselines.json --out baselines/configs/baselines_frozen.json
"""
import argparse
import copy
import glob
import json

import pandas as pd

from .run import METHODS, SPECIAL


def fscore(cr, contam):
    p = 100.0 - contam
    return 2 * cr * p / (cr + p).clip(lower=1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--tune-seqs", nargs="+", required=True)
    ap.add_argument("--base-config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    files = [f for pat in a.csv for f in glob.glob(pat)]
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    seqs = [s if s.startswith("rgbd_") else "rgbd_bonn_" + s for s in a.tune_seqs]
    df = df[df.seq.isin(seqs)]
    df["F"] = fscore(df.completion_ratio, df.contamination)
    cfg = json.load(open(a.base_config))
    frozen = copy.deepcopy(cfg)
    frozen["note"] = (f"FROZEN baseline settings, selected by baselines.tune on {', '.join(seqs)} "
                      f"(max mean F of completion ratio and 100-contamination). Sweep CSVs: {', '.join(files)}")
    for m in METHODS:
        d = df[df.method == m]
        if d.empty:
            continue
        g = d.groupby("params").agg(F=("F", "mean"), CR=("completion_ratio", "mean"),
                                    contam=("contamination", "mean"), rev=("revealed_recall", "mean"),
                                    n=("seq", "nunique")).reset_index()
        g = g[g.n == len(seqs)].sort_values("F", ascending=False)
        print(f"\n{m}: top 5 of {len(g)}")
        print(g.head(5).to_string(index=False))
        best = json.loads(g.iloc[0].params)
        mc = frozen["methods"][m]
        for k, v in best.items():
            if k in SPECIAL:
                mc[k] = v
            elif k in ("dyn_candidates",) or k in mc.get("fusion", {}):
                mc.setdefault("fusion", {})[k] = v
            else:
                mc.setdefault("rule_params", {})[k] = v
        mc["selected_by"] = dict(F=round(float(g.iloc[0].F), 3), CR=round(float(g.iloc[0].CR), 2),
                                 contam=round(float(g.iloc[0].contam), 2), rev=round(float(g.iloc[0].rev), 2))
    json.dump(frozen, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
