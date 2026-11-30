"""Step 6: all metrics.json -> CSV + LaTeX tables for the report.

    python make_tables.py --results-root results --out tables

Writes
    tables/per_sequence.csv   every method x sequence
    tables/summary.csv        mean over sequences per method
    tables/main_table.tex     means, best value per column in bold
    tables/per_sequence.tex   one block per sequence
Re-run it whenever results change; the report tables update automatically.
"""
import argparse
import csv
import glob
import json
import math
import os

from eval3d.metrics import METRICS, TAU_METRICS

ORDER = ["native_masking", "temporal_voting", "mask_aggregation", "ours"]
NAMES = {"native_masking": "Native masking", "temporal_voting": "Temporal voting",
         "mask_aggregation": "Mask aggregation", "ours": "Ours"}


def mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def latex_table(rows, cols, caption, label):
    """rows: list of (name, {metric: value})."""
    best = {}
    for c in cols:
        vals = [r[1].get(c) for r in rows if r[1].get(c) is not None and not math.isnan(r[1].get(c))]
        if vals:
            best[c] = max(vals) if METRICS[c][1] else min(vals)
    head = " & ".join(METRICS[c][0] + (" $\\uparrow$" if METRICS[c][1] else " $\\downarrow$") for c in cols)
    lines = ["\\begin{table}[t]", "\\centering", "\\small",
             "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule", f"Method & {head} \\\\", "\\midrule"]
    for name, m in rows:
        cells = []
        for c in cols:
            v = m.get(c)
            if v is None or math.isnan(v):
                cells.append("--")
            else:
                s = f"{v:.2f}"
                cells.append(f"\\textbf{{{s}}}" if c in best and abs(v - best[c]) < 1e-9 else s)
        lines.append(f"{NAMES.get(name, name)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--out", default="tables")
    ap.add_argument("--exclude-seq", default="", help="comma list, e.g. rgbd_bonn_static")
    ap.add_argument("--tau-cm", type=int, default=None,
                    help="threshold for completion ratio / contamination / revealed recall columns, e.g. 10 "
                         "(default: the --tau used in evaluate.py, 5 cm)")
    a = ap.parse_args()
    excl = set(filter(None, a.exclude_seq.split(",")))

    data = {}
    for p in glob.glob(os.path.join(a.results_root, "*", "*", "metrics.json")):
        seq = os.path.basename(os.path.dirname(p))
        method = os.path.basename(os.path.dirname(os.path.dirname(p)))
        if seq not in excl:
            m = json.load(open(p))
            if a.tau_cm is not None:      # swap the threshold-dependent columns
                for k in TAU_METRICS:
                    m[k] = m.get(f"{k}_{a.tau_cm}cm", float("nan"))
            data.setdefault(method, {})[seq] = m
    if not data:
        raise SystemExit("no metrics.json found")
    methods = [m for m in ORDER if m in data] + sorted(m for m in data if m not in ORDER)
    seqs = sorted({s for m in data.values() for s in m})
    cols = [c for c in METRICS if any(not math.isnan(v.get(c, float("nan")))
                                      for m in data.values() for v in m.values())]
    os.makedirs(a.out, exist_ok=True)
    sfx = "" if a.tau_cm is None else f"_tau{a.tau_cm}cm"

    with open(os.path.join(a.out, f"per_sequence{sfx}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "sequence"] + cols)
        for m in methods:
            for s in seqs:
                if s in data[m]:
                    w.writerow([m, s] + [f"{data[m][s].get(c, float('nan')):.4f}" for c in cols])

    summary = [(m, {c: mean([data[m][s].get(c) for s in data[m]]) for c in cols}) for m in methods]
    with open(os.path.join(a.out, f"summary{'' if a.tau_cm is None else f'_tau{a.tau_cm}cm'}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n_sequences"] + cols)
        for m, v in summary:
            w.writerow([m, len(data[m])] + [f"{v[c]:.4f}" for c in cols])

    with open(os.path.join(a.out, f"main_table{'' if a.tau_cm is None else f'_tau{a.tau_cm}cm'}.tex"), "w") as f:
        tau_txt = a.tau_cm if a.tau_cm is not None else 5
        f.write(latex_table(summary, cols, f"Mean over {len(seqs)} Bonn sequences ($\\tau$ = {tau_txt} cm).",
                            "tab:main"))
    blocks = []
    for s in seqs:
        rows = [(m, data[m][s]) for m in methods if s in data[m]]
        blocks.append(latex_table(rows, cols, s.replace("_", "\\_"), "tab:" + s))
    with open(os.path.join(a.out, f"per_sequence{sfx}.tex"), "w") as f:
        f.write("\n\n".join(blocks))

    w = max(len(m) for m in methods) + 2
    print("method".ljust(w) + "".join(METRICS[c][0].rjust(22) for c in cols))
    for m, v in summary:
        print(m.ljust(w) + "".join(f"{v[c]:22.2f}" for c in cols))
    print(f"\ntables written to {a.out}/")


if __name__ == "__main__":
    main()
