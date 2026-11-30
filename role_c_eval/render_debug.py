"""Picture of a sequence's ground truth: grey = never seen, blue = seen (G_obs),
orange = revealed (R). Three views of the same points, saved as one PNG.

    pip install matplotlib        (once)
    python render_debug.py --gt gt/rgbd_bonn_balloon.npz --out gt/rgbd_bonn_balloon.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-points", type=int, default=150_000)
    a = ap.parse_args()

    g = np.load(a.gt)
    P = g["points"].astype(float)
    obs, rev = g["observed"], g["revealed"]
    # Use the scan's own main axes so the views line up with the room's walls.
    C = P[obs] - P[obs].mean(0)
    _, _, Vt = np.linalg.svd(C[::max(1, len(C) // 50000)], full_matrices=False)
    Q = (P - P[obs].mean(0)) @ Vt.T
    rng = np.random.default_rng(0)

    def pick(mask, n):
        i = np.flatnonzero(mask)
        return i if len(i) <= n else rng.choice(i, n, replace=False)

    groups = [(pick(~obs, a.max_points // 3), "#cfcfcf", 0.3, "never seen"),
              (pick(obs & ~rev, a.max_points // 2), "#3b82f6", 0.6, "seen (G_obs)"),
              (pick(rev, a.max_points // 3), "#f97316", 1.2, "revealed (R)")]
    views = [((0, 1), "view 1 (from above / main plane)"), ((0, 2), "view 2"), ((1, 2), "view 3")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    for ax, ((i, j), title) in zip(axes, views):
        for idx, col, s, lab in groups:
            ax.scatter(Q[idx, i], Q[idx, j], s=s, c=col, label=lab, linewidths=0, rasterized=True)
        ax.set_aspect("equal"); ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(markerscale=12, loc="upper left", fontsize=9)
    name = a.gt.split("/")[-1].replace(".npz", "")
    fig.suptitle(f"{name}: {obs.sum():,} seen, {rev.sum():,} revealed "
                 f"({100 * rev.sum() / max(obs.sum(), 1):.1f}% of seen)", fontsize=13)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
