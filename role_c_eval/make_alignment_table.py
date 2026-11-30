"""LaTeX table of the per-sequence evaluation setup: frame window, ground-truth
alignment refinement, and the size of G_obs and R.

    python make_alignment_table.py --out tables/alignment.tex

Reads windows.txt, logs/<seq>_before.txt / _after.txt (diagnose_alignment.py) and
gt/<seq>_summary.json (prepare_sequence_gt.py).
"""
import argparse
import json
import os
import re

# balloon and balloon2 were diagnosed interactively (outputs recorded on Nov 23)
FALLBACK = {"rgbd_bonn_balloon": (6.06, 0.80, 2.84, 2.05),
            "rgbd_bonn_balloon2": (8.47, 1.17, 3.19, 2.24)}


def parse(seq):
    b, a = f"logs/{seq}_before.txt", f"logs/{seq}_after.txt"
    if os.path.exists(b) and os.path.exists(a):
        tb, ta = open(b).read(), open(a).read()
        m = re.search(r"ICP correction: translation ([\d.]+) cm, rotation ([\d.]+) deg", tb)
        mb = re.search(r"static-looking points only: median ([\d.]+) cm", tb)
        ma = re.search(r"static-looking points only: median ([\d.]+) cm", ta)
        if m and mb and ma:
            return float(m.group(1)), float(m.group(2)), float(mb.group(1)), float(ma.group(1))
    return FALLBACK.get(seq)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", default="windows.txt")
    ap.add_argument("--gt-dir", default="gt")
    ap.add_argument("--out", default="tables/alignment.tex")
    a = ap.parse_args()

    rows, plain = [], []
    for line in open(a.windows):
        if not line.strip() or line.startswith("#"):
            continue
        name, start, stride = line.split()[:3]
        seq = "rgbd_bonn_" + name
        al = parse(seq)
        sm = os.path.join(a.gt_dir, seq + "_summary.json")
        g = json.load(open(sm)) if os.path.exists(sm) else None
        last = int(start) + 109 * int(stride)
        cells = [name.replace("_", "\\_"), f"{start}--{last}", stride]
        cells += [f"{al[0]:.1f} / {al[1]:.2f}", f"{al[2]:.2f} $\\rightarrow$ {al[3]:.2f}"] if al else ["--", "--"]
        cells += [f"{g['observed'] / 1000:.1f}k", f"{g['revealed'] / 1000:.1f}k ({g['revealed_pct_of_observed']:.0f}\\%)"] \
            if g else ["--", "--"]
        rows.append(" & ".join(cells) + " \\\\")
        plain.append((name, start, stride, al, g))
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}",
         "\\begin{tabular}{lcccccc}", "\\toprule",
         "Sequence & Frames & Str. & ICP (cm / $^\\circ$) & Med.\\ (cm) & $|G_{obs}|$ & $|R|$ \\\\",
         "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
         "\\caption{Evaluation setup per sequence. Frames: the 110-frame window (Bonn frame indices) and "
         "stride. ICP: rigid refinement of the official ground-truth-to-scan transform. Med.: median distance "
         "from static sensor points to the scan before $\\rightarrow$ after refinement. "
         "$|G_{obs}|$: observed scan points (2\\,cm spacing); $|R|$: revealed points.}",
         "\\label{tab:eval_setup}", "\\end{table*}"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    for name, start, stride, al, g in plain:
        print(f"{name:26s} {start:>4s}/{stride}  "
              + (f"ICP {al[0]:5.2f} cm {al[1]:4.2f} deg  median {al[2]:.2f} -> {al[3]:.2f} cm  " if al else "ICP --  ")
              + (f"G_obs {g['observed']:7,d}  R {g['revealed']:6,d}" if g else "gt --"))
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
