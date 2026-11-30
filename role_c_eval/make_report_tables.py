"""Final report tables, grouped the way the team agreed.

    python make_report_tables.py --results-root results --out tables

Reads results/<method>/<seq>/metrics.json (run evaluate.py first; <seq> may be
'balloon' or 'rgbd_bonn_balloon'). Writes
    tables/main_results.tex   methods x metrics, blocks: Main-6 mean | 4-untuned mean
    tables/separate.tex       crowd, person_tracking (alignment-limited, dagger) and
                              placing_obstructing_box (cache failure, double dagger), per sequence
    tables/ablations.tex      ours vs the ablations, Main-6 mean
    tables/all_runs.csv       every method x sequence x metric
Best value per column (within a block) is bold. Delay = mean over sequences of each
sequence's median recovery delay.
"""
import argparse
import csv
import glob
import json
import math
import os

MAIN6 = ["balloon", "balloon2", "crowd2", "synchronous", "moving_obstructing_box", "removing_obstructing_box"]
TUNING = ["balloon", "moving_obstructing_box"]
SEPARATE = [("crowd", "\\dag"), ("person_tracking", "\\dag"), ("placing_obstructing_box", "\\ddag")]
METHODS = ["native_masking", "temporal_voting", "mask_aggregation", "ours"]
ABLATIONS = ["ours", "abl_no_seen_through", "abl_occ_negative", "abl_no_conf", "abl_no_dynmask", "abl_offline"]
NAMES = {"native_masking": "Native masking", "temporal_voting": "Temporal voting",
         "mask_aggregation": "Mask aggregation", "ours": "Ours",
         "abl_no_seen_through": "w/o seen-through penalty", "abl_occ_negative": "Occluded as negative",
         "abl_no_conf": "w/o confidence weighting", "abl_no_dynmask": "w/o dynamic mask",
         "abl_offline": "Offline (non-causal)"}
# key, header, higher-is-better
COLS = [("accuracy_cm", "Acc.\\,(cm)", False),
        ("completion_ratio", "Comp.\\,(\\%)", True),
        ("contamination", "Cont.$_{5}$\\,(\\%)", False),
        ("contamination_10cm", "Cont.$_{10}$\\,(\\%)", False),
        ("revealed_recall", "Rev.\\,rec.\\,(\\%)", True),
        ("recovery_delay_median_frames", "Delay\\,(fr)", False),
        ("runtime_s_per_frame", "ms/fr", False)]


def short(seq):
    return seq[len("rgbd_bonn_"):] if seq.startswith("rgbd_bonn_") else seq


def val(m, key):
    v = m.get(key, float("nan"))
    if key == "runtime_s_per_frame" and v is not None and not math.isnan(v):
        v = v * 1000
    return float("nan") if v is None else float(v)


def mean(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def fmt(v, best, hib):
    if math.isnan(v):
        return "--"
    s = f"{v:.1f}"
    return f"\\textbf{{{s}}}" if best is not None and abs(v - best) < 1e-9 else s


def block_rows(rows, cols):
    """rows: [(label, {key: value})] -> latex lines with bold best per column."""
    best = {}
    for k, _, hib in cols:
        vs = [r[1][k] for r in rows if not math.isnan(r[1][k])]
        if len(vs) > 1 and max(vs) - min(vs) > 1e-9:   # no bold when everything ties
            best[k] = max(vs) if hib else min(vs)
    return [f"{lab} & " + " & ".join(fmt(r[k], best.get(k), hib) for k, _, hib in cols) + " \\\\"
            for lab, r in rows]


def table(blocks, cols, caption, label, first="Method"):
    head = " & ".join(h + (" $\\uparrow$" if hib else " $\\downarrow$") for _, h, hib in cols)
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3.5pt}",
         "\\begin{tabular}{l" + "c" * len(cols) + "}",
         "\\toprule", f"{first} & {head} \\\\"]
    for title, rows in blocks:
        L.append("\\midrule")
        if title:
            L.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\textit{{{title}}}}} \\\\")
        L += block_rows(rows, cols)
    L += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table*}"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", required=True, nargs="+", help="one or more results folders")
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()

    data = {}
    for root in a.results_root:
        for p in glob.glob(os.path.join(root, "*", "*", "metrics.json")):
            seq = short(os.path.basename(os.path.dirname(p)))
            meth = os.path.basename(os.path.dirname(os.path.dirname(p)))
            data.setdefault(meth, {})[seq] = json.load(open(p))
    if not data:
        raise SystemExit("no metrics.json found; run evaluate.py first")
    os.makedirs(a.out, exist_ok=True)
    untuned = [s for s in MAIN6 if s not in TUNING]

    def group_mean(meth, seqs):
        d = data.get(meth, {})
        missing = [s for s in seqs if s not in d]
        r = {k: mean([val(d[s], k) for s in seqs if s in d]) for k, _, _ in COLS}
        return r, missing

    warn = []
    blocks = []
    for title, seqs in [(f"Main {len(MAIN6)} (mean)", MAIN6), (f"{len(untuned)} untuned (mean)", untuned)]:
        rows = []
        for meth in METHODS:
            if meth in data:
                r, miss = group_mean(meth, seqs)
                rows.append((NAMES[meth], r))
                warn += [f"{meth} missing {s}" for s in miss]
        blocks.append((title, rows))
    cap = ("Results on Bonn. Main 6 = balloon, balloon2, crowd2, synchronous, moving\\_obstructing\\_box, "
           "removing\\_obstructing\\_box; the 4 untuned exclude the two tuning sequences (balloon, "
           "moving\\_obstructing\\_box). Cont.$_{5}$ / Cont.$_{10}$: share of map points farther than 5 / 10 cm "
           "from the scan. Delay: mean over sequences of the per-sequence median recovery delay. "
           "Completion and revealed recall at $\\tau$ = 5 cm.")
    open(os.path.join(a.out, "main_results.tex"), "w").write(table(blocks, COLS, cap, "tab:main"))

    sblocks = []
    for seq, mark in SEPARATE:
        rows = [(NAMES[m], {k: val(data[m][seq], k) for k, _, _ in COLS})
                for m in METHODS if m in data and seq in data[m]]
        if rows:
            sblocks.append((seq.replace("_", "\\_") + f"$^{{{mark}}}$", rows))
    if sblocks:
        cap2 = ("Sequences reported separately and not averaged. $\\dag$ alignment-limited (MonST3R's depth "
                "scale varies with how much of the frame people cover, so the scan alignment cannot reach 5 cm). "
                "$\\ddag$ backbone failure (MonST3R's depth scale jumps within the sequence).")
        open(os.path.join(a.out, "separate.tex"), "w").write(table(sblocks, COLS, cap2, "tab:separate"))

    arows = []
    for meth in ABLATIONS:
        if meth in data:
            r, miss = group_mean(meth, MAIN6)
            arows.append((NAMES.get(meth, meth.replace("_", "\\_")), r))
            warn += [f"{meth} missing {s}" for s in miss]
    if len(arows) > 1:
        cap3 = "Ablations of our method, mean over the Main 6 sequences."
        open(os.path.join(a.out, "ablations.tex"), "w").write(
            table([("", arows)], COLS, cap3, "tab:ablations", first="Variant"))

    keys = sorted({k for d in data.values() for m in d.values() for k, v in m.items() if isinstance(v, (int, float))})
    with open(os.path.join(a.out, "all_runs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "sequence", "group"] + keys)
        for meth in sorted(data):
            for seq in sorted(data[meth]):
                grp = "main" if seq in MAIN6 else ("separate" if seq in dict(SEPARATE) else "other")
                w.writerow([meth, seq, grp] + [data[meth][seq].get(k, "") for k in keys])

    # console summary
    print(f"{'':26s}" + "".join(f"{k[:14]:>15s}" for k, _, _ in COLS))
    for title, rows in blocks + ([("Ablations (Main 6)", arows)] if len(arows) > 1 else []):
        print(title)
        for lab, r in rows:
            print(f"  {lab:24s}" + "".join(f"{r[k]:15.1f}" for k, _, _ in COLS))
    for t, rows in sblocks:
        print(t.replace("\\_", "_").replace("$^{\\dag}$", " (dagger)").replace("$^{\\ddag}$", " (ddagger)"))
        for lab, r in rows:
            print(f"  {lab:24s}" + "".join(f"{r[k]:15.1f}" for k, _, _ in COLS))
    if warn:
        print("\nMISSING RUNS:\n  " + "\n  ".join(sorted(set(warn))))
    print(f"\nwritten: {', '.join(sorted(os.listdir(a.out)))}  in {a.out}/")


if __name__ == "__main__":
    main()
