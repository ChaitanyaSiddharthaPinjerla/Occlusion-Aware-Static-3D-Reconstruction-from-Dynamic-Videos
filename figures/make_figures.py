"""All Role D figures and tables (headless: numpy + scipy + matplotlib only, no Open3D/GL needed).

    python -m figures.make_figures maps      --results-root results --cache-root cache/bonn --gt-dir gt --seq balloon --out figures/out
    python -m figures.make_figures timestrip --results-root results --cache-root cache/bonn --gt-dir gt --seq balloon --out figures/out
    python -m figures.make_figures delay     --results-root results --gt-dir gt --out figures/out [--seq balloon]
    python -m figures.make_figures tradeoff  --csv "sweeps/*.csv" --frozen baselines/configs/baselines_frozen.json --out figures/out
    python -m figures.make_figures tables    --results-root results --csv "sweeps/*.csv" --out figures/out
    python -m figures.make_figures all       ... (everything above, every sequence found)

maps       side-by-side static maps of every method, rendered from a virtual camera behind the
           sequence's middle frame, each point coloured by its distance to the laser scan
           (blue -> yellow below tau = 5 cm, red = contamination, i.e. > tau)       [figs 1 + 2]
timestrip  the revealed set R seen from the camera, at several frames, per method:
           grey = not yet uncovered, orange = uncovered but not in the map, green = in the map  [fig 3]
delay      recovery-delay histogram per method (same matching as Role C's metric)        [fig 4]
tradeoff   contamination vs completion ratio as each method's main knob changes         [fig 5]
tables     LaTeX: ablation table, baseline-sweep tables (best k etc.)
"""
import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

TAU = 0.05
ORDER = ["native_masking", "temporal_voting", "mask_aggregation", "ours"]
NAMES = {"native_masking": "Native masking", "temporal_voting": "Temporal voting",
         "mask_aggregation": "Mask aggregation", "ours": "Ours (visibility)",
         "abl_no_seen_through": "No seen-through penalty", "abl_occ_negative": "Occluded = negative",
         "abl_no_conf": "No confidence weighting", "abl_no_dynmask": "No dynamic mask",
         "abl_offline": "Offline (all frames)"}
COLORS = {"native_masking": "#7f7f7f", "temporal_voting": "#1f77b4", "mask_aggregation": "#9467bd",
          "ours": "#d62728"}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "figure.dpi": 150, "savefig.bbox": "tight"})


# ----------------------------------------------------------------------------- io
def seqname(s):
    return s if s.startswith("rgbd_") else "rgbd_bonn_" + s


def cdir(root, s):
    """Cache folder: `balloon/` (Role A) or `rgbd_bonn_balloon/` (fake cache)."""
    for d in (seqname(s), short(seqname(s))):
        if os.path.isdir(os.path.join(root, d)):
            return os.path.join(root, d)
    return os.path.join(root, seqname(s))


def short(s):
    return s.replace("rgbd_bonn_", "")


def read_ply(path):
    with open(path, "rb") as f:
        n, props = 0, []
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                t, name = line.split()[1:3]
                props.append((name, {"float": "<f4", "uchar": "u1", "double": "<f8"}[t]))
            elif line == "end_header":
                break
        arr = np.frombuffer(f.read(n * np.dtype(props).itemsize), dtype=props, count=n)
    return np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)


def methods_in(results_root, seq, wanted=None):
    ms = [m for m in (wanted or ORDER) if os.path.exists(os.path.join(results_root, m, seq, "static.ply"))]
    return ms


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".png"))


# ----------------------------------------------------------------------------- camera / rendering
def load_cams(cache_dir):
    from fusion.cache import load_poses, load_sim3
    poses = load_poses(os.path.join(cache_dir, "poses.txt"))
    S, _ = load_sim3(os.path.join(cache_dir, "sim3.json"))
    K = np.load(os.path.join(cache_dir, "intrinsics.npy"))
    K = np.broadcast_to(K, (len(poses), 3, 3)) if K.ndim == 2 else K
    D = np.load(os.path.join(cache_dir, "depth_0000.npy"), mmap_mode="r")
    A = S[None] @ poses
    return A, K, D.shape


def rigid_cam(A, back=0.0, up=0.0):
    """A: camera->scan (may contain scale). Returns world->camera (R, c) of a rigid camera
    pulled back `back` m along its viewing axis (and `up` m against its y axis)."""
    s = abs(np.linalg.det(A[:3, :3])) ** (1 / 3)
    R = A[:3, :3] / s
    c = A[:3, 3] - back * R[:, 2] - up * R[:, 1]
    return R, c


def render(P, C, R, c, K, hw, fscale=1.0, splat=2, bg=1.0):
    """Painter's-algorithm point splatting. P (n,3) world, C (n,3) rgb in [0,1]."""
    H, W = hw
    Xc = (P - c) @ R
    z = Xc[:, 2]
    ok = z > 0.05
    Xc, z, C = Xc[ok], z[ok], C[ok]
    f = np.array([K[0, 0], K[1, 1]]) * fscale
    u = np.rint(f[0] * Xc[:, 0] / z + K[0, 2]).astype(int)
    v = np.rint(f[1] * Xc[:, 1] / z + K[1, 2]).astype(int)
    img = np.full((H, W, 3), bg, np.float32)
    zb = np.full((H, W), np.inf, np.float32)
    o = np.argsort(-z)  # far first, near overwrite
    for du in range(splat):
        for dv in range(splat):
            uu, vv = u[o] + du, v[o] + dv
            m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            uu, vv, zz, cc = uu[m], vv[m], z[o][m], C[o][m]
            img[vv, uu] = cc   # later (nearer) writes win
            zb[vv, uu] = np.minimum(zb[vv, uu], zz)
    return img


def content_box(img, bg=1.0, margin=8):
    m = np.any(np.abs(img - bg) > 1e-3, axis=2)
    if not m.any():
        return (0, img.shape[0], 0, img.shape[1])
    r, c = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    return (max(r[0] - margin, 0), min(r[-1] + margin + 1, img.shape[0]),
            max(c[0] - margin, 0), min(c[-1] + margin + 1, img.shape[1]))


def union_box(a, b):
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])) if a else b


def crop(img, box):
    return img[box[0]:box[1], box[2]:box[3]]


DIST_CMAP = LinearSegmentedColormap.from_list("d", ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61"])


def dist_colors(d):
    C = DIST_CMAP(np.clip(d / TAU, 0, 1))[:, :3]
    C[d > TAU] = (0.85, 0.05, 0.05)
    return C


# ----------------------------------------------------------------------------- figs 1 + 2: maps
def fig_maps(a, seq):
    seq = seqname(seq)
    ms = methods_in(a.results_root, seq, a.methods)
    if not ms:
        return
    gt = np.load(os.path.join(a.gt_dir, seq + ".npz"))
    G = gt["points"].astype(np.float64)
    tree = cKDTree(G)
    A, K, hw = load_cams(cdir(a.cache_root, seq))
    mid = len(A) // 2
    views = [("camera view", rigid_cam(A[mid], back=a.back, up=0.3), 0.55)]
    # top-down: look down the scene's vertical axis (cameras are held roughly upright, image y = down)
    Go = G[gt["observed"].astype(bool)]
    ctr = Go.mean(0)
    ups = -np.mean([Ai[:3, 1] / np.linalg.norm(Ai[:3, 1]) for Ai in A], 0)
    ups /= np.linalg.norm(ups)
    fwd = -ups
    x = A[mid][:3, 0] - np.dot(A[mid][:3, 0], fwd) * fwd
    x /= np.linalg.norm(x)
    y = np.cross(fwd, x)
    Rt = np.stack([x, y, fwd], 1)
    span = np.ptp((Go - ctr) @ np.stack([x, y], 1), axis=0).max()
    ct = ctr - fwd * (span * 1.1)
    views.append(("top view", (Rt, ct), 0.5))

    stats, imgs = {}, {}
    big = (hw[0] * 2, hw[1] * 2)
    Kbig = [k.copy() for k in K[mid:mid + 1]][0]
    Kbig[0, 2] += hw[1] / 2
    Kbig[1, 2] += hw[0] / 2
    boxes = [None] * len(views)
    for m in ms:
        P = read_ply(os.path.join(a.results_root, m, seq, "static.ply"))
        d, _ = tree.query(P, workers=-1)
        stats[m] = (len(P), 100 * (d > TAU).mean())
        Cc = dist_colors(d)
        for i, (vname, (R, c), fs) in enumerate(views):
            img = render(P, Cc, R, c, Kbig, big, fscale=fs * 1.6, splat=2)
            imgs[m, i] = img
            boxes[i] = union_box(boxes[i], content_box(img))
    fig, axes = plt.subplots(len(views), len(ms), figsize=(3.2 * len(ms), 2.6 * len(views)), squeeze=False)
    for j, m in enumerate(ms):
        for i, (vname, _, _) in enumerate(views):
            ax = axes[i, j]
            ax.imshow(crop(imgs[m, i], boxes[i]))
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(f"{NAMES.get(m, m)}\n{stats[m][0] / 1e3:.0f}k pts, contam. {stats[m][1]:.1f}%")
            if j == 0:
                ax.set_ylabel(vname)
    sm = plt.cm.ScalarMappable(cmap=DIST_CMAP, norm=plt.Normalize(0, TAU * 100))
    cb = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("distance to scan (cm); red = > 5 cm")
    fig.suptitle(f"{short(seq)}: static maps", y=1.0)
    save(fig, a.out, f"maps_{short(seq)}")


# ----------------------------------------------------------------------------- R acceptance
def revealed_accept(a, m, seq, gt):
    """For each point of R: frame its nearest accepted voxel (within tau) was accepted, else -1."""
    R = gt["points"][gt["revealed"].astype(bool)].astype(np.float64)
    p = os.path.join(a.results_root, m, seq, "accept_log.npz")
    if not os.path.exists(p) or len(R) == 0:
        return R, None
    L = np.load(p)
    acc = L["accept_frame"].astype(np.int64)
    keep = (acc >= 0) & (L["final_state"] == 1)
    X = L["xyz"][keep].astype(np.float64)
    if len(X) == 0:
        return R, np.full(len(R), -1)
    d, i = cKDTree(X).query(R, workers=-1)
    return R, np.where(d < TAU, acc[keep][i], -1)


# ----------------------------------------------------------------------------- fig 3: time strip
def fig_timestrip(a, seq):
    seq = seqname(seq)
    ms = methods_in(a.results_root, seq, a.methods)
    gt = np.load(os.path.join(a.gt_dir, seq + ".npz"))
    rev = gt["revealed"].astype(bool)
    if not ms or rev.sum() == 0:
        return
    fv = gt["first_visible"][rev]
    A, K, hw = load_cams(cdir(a.cache_root, seq))
    R = gt["points"][rev].astype(np.float64)
    # camera: the frame that sees most of R
    best, tbest = -1, 0
    for t in range(0, len(A), 5):
        Rr, c = rigid_cam(A[t])
        Xc = (R - c) @ Rr
        z = Xc[:, 2]
        u = K[t][0, 0] * Xc[:, 0] / np.maximum(z, 1e-6) + K[t][0, 2]
        v = K[t][1, 1] * Xc[:, 1] / np.maximum(z, 1e-6) + K[t][1, 2]
        n = ((z > 0.1) & (u >= 0) & (u < hw[1]) & (v >= 0) & (v < hw[0])).sum()
        if n > best:
            best, tbest = n, t
    Rr, c = rigid_cam(A[tbest], back=0.5)
    n = len(A)
    q = np.quantile(fv, [0.1, 0.5, 0.9])
    frames = sorted({int(q[0]), int(q[1]), int((q[1] + q[2]) / 2), int(q[2]), n - 1})
    Gobs = gt["points"][gt["observed"].astype(bool) & ~rev].astype(np.float64)
    bgC = np.full((len(Gobs), 3), 0.85)
    rbox = content_box(render(R, np.zeros((len(R), 3)), Rr, c, K[tbest], hw, fscale=0.7, splat=2), margin=25)
    rgb_row = os.path.exists(os.path.join(cdir(a.cache_root, seq), f"rgb_{frames[0]:04d}.png"))
    rows = len(ms) + int(rgb_row)
    fig, axes = plt.subplots(rows, len(frames), figsize=(2.3 * len(frames), 1.9 * rows), squeeze=False)
    if rgb_row:
        from PIL import Image
        for j, t in enumerate(frames):
            axes[0, j].imshow(Image.open(os.path.join(cdir(a.cache_root, seq), f"rgb_{t:04d}.png")))
            axes[0, j].set_title(f"frame {t}")
    curves = {}
    for i, m in enumerate(ms):
        _, af = revealed_accept(a, m, seq, gt)
        if af is None:
            continue
        curves[m] = af
        for j, t in enumerate(frames):
            C = np.empty((len(R), 3))
            C[:] = (0.45, 0.45, 0.45)                     # not yet uncovered
            C[fv <= t] = (1.0, 0.6, 0.0)                  # uncovered, not in map
            C[(fv <= t) & (af >= 0) & (af <= t)] = (0.1, 0.65, 0.2)   # in map
            img = render(np.vstack([Gobs, R]), np.vstack([bgC, C]), Rr, c, K[tbest], hw, fscale=0.7, splat=2)
            ax = axes[i + int(rgb_row), j]
            ax.imshow(crop(img, rbox))
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0 and not rgb_row:
                ax.set_title(f"frame {t}")
            if j == 0:
                ax.set_ylabel(NAMES.get(m, m), fontsize=8)
    for ax in axes[0]:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"{short(seq)}: revealed region R ({len(R):,} scan pts). grey = still hidden, "
                 f"orange = uncovered, not in map, green = in map", y=1.0)
    save(fig, a.out, f"timestrip_{short(seq)}")

    # companion curve: share of uncovered R that is in the map, per frame
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ts = np.arange(n)
    for m, af in curves.items():
        y = [100 * ((af >= 0) & (af <= t) & (fv <= t)).sum() / max((fv <= t).sum(), 1) for t in ts]
        ax.plot(ts, y, label=NAMES.get(m, m), color=COLORS.get(m))
    ax.plot(ts, [100 * (fv <= t).mean() for t in ts], "k:", lw=1, label="uncovered so far (% of R)")
    ax.set_xlabel("frame"), ax.set_ylabel("% of uncovered R in the map")
    ax.set_ylim(0, 102), ax.grid(alpha=0.3), ax.legend(fontsize=7)
    ax.set_title(short(seq))
    save(fig, a.out, f"revealed_curve_{short(seq)}")


# ----------------------------------------------------------------------------- fig 4: delay hist
def fig_delay(a, seqs):
    delays = {}
    for seq in seqs:
        gt = np.load(os.path.join(a.gt_dir, seq + ".npz"))
        fv = gt["first_visible"][gt["revealed"].astype(bool)]
        for m in methods_in(a.results_root, seq, a.methods):
            _, af = revealed_accept(a, m, seq, gt)
            if af is None:
                continue
            hit = af >= 0
            delays.setdefault(m, []).append(np.clip(af[hit] - fv[hit], 0, None))
    if not delays:
        return
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    hi = max(np.percentile(np.concatenate(v), 99) for v in delays.values())
    bins = np.arange(0, max(hi, 10) + 2, 2)
    for m, v in delays.items():
        v = np.concatenate(v)
        ax.hist(v, bins=bins, histtype="step", lw=1.5, density=True, color=COLORS.get(m),
                label=f"{NAMES.get(m, m)} (median {np.median(v):.0f}, mean {v.mean():.1f})")
    ax.set_xlabel("recovery delay (frames)"), ax.set_ylabel("share of revealed points")
    ax.legend(fontsize=7), ax.grid(alpha=0.3)
    ax.set_title("Recovery delay: " + (short(seqs[0]) if len(seqs) == 1 else f"{len(seqs)} sequences pooled"))
    save(fig, a.out, "delay_hist" + (f"_{short(seqs[0])}" if len(seqs) == 1 else ""))


# ----------------------------------------------------------------------------- fig 5: trade-off
def load_sweeps(pattern):
    import pandas as pd
    files = [f for p in pattern for f in glob.glob(p)]
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def frozen_params(path):
    if not path or not os.path.exists(path):
        return {}
    cfg = json.load(open(path))
    out = {}
    for m, mc in cfg["methods"].items():
        p = dict(mc.get("rule_params", {}))
        for k in ("conf_rel", "mask_w", "mask_r"):
            if k in mc:
                p[k] = mc[k]
        out[m] = p
    return out


# method -> (sweep group, knob shown on the curve, label)
KNOBS = {"ours": ("ours_theta", "theta", r"$\theta$"),
         "temporal_voting": ("temporal_voting", "k", "k"),
         "native_masking": ("native_masking", "conf_rel", "conf"),
         "mask_aggregation": ("mask_aggregation", "dyn_frac", "dyn. frac")}


def tradeoff_curve(df, m, frozen):
    """Mean over sequences, varying the knob, other params fixed at the frozen value
    (or, if no frozen file, at the best-F value)."""
    import pandas as pd
    group, knob, _ = KNOBS[m]
    d = df[(df.group == group) & df.contamination.notna()].copy()   # drop empty maps
    if d.empty:
        return None
    pcols = [c for c in d.columns if c.startswith("p_") and c != f"p_{knob}" and d[c].nunique() > 1]
    fz = frozen.get(m, {})
    if pcols:
        if all(c[2:] in fz for c in pcols):
            sel = np.ones(len(d), bool)
            for c in pcols:
                sel &= np.isclose(d[c].astype(float), float(fz[c[2:]]))
            d = d[sel]
        else:  # pick the other params with the best mean F
            d["F"] = 2 * d.completion_ratio * (100 - d.contamination) / (d.completion_ratio + 100 - d.contamination)
            best = d.groupby(pcols).F.mean().idxmax()
            best = best if isinstance(best, tuple) else (best,)
            for c, v in zip(pcols, best):
                d = d[d[c] == v]
    g = d.groupby(f"p_{knob}").agg(CR=("completion_ratio", "mean"), C=("contamination", "mean"),
                                    rev=("revealed_recall", "mean"), n=("seq", "nunique")).reset_index()
    return g.sort_values(f"p_{knob}")


def fig_tradeoff(a):
    df = load_sweeps(a.csv)
    if df is None:
        return
    frozen = frozen_params(a.frozen)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for m in ORDER:
        g = tradeoff_curve(df, m, frozen)
        if g is None or g.empty:
            continue
        knob, lab = KNOBS[m][1], KNOBS[m][2]
        for ax, ycol, ylab in ((axes[0], "C", "contamination (%)"), (axes[1], "rev", "revealed recall (%)")):
            ax.plot(g.CR, g[ycol], "-o", ms=3, color=COLORS[m], label=f"{NAMES[m]} (vary {lab})")
            for _, r in g.iloc[[0, -1]].iterrows():
                ax.annotate(f"{lab}={r[f'p_{knob}']:g}", (r.CR, r[ycol]), fontsize=6, color=COLORS[m],
                            xytext=(3, 3), textcoords="offset points")
            if m in frozen and knob in frozen[m]:
                r = g[np.isclose(g[f"p_{knob}"].astype(float), float(frozen[m][knob]))]
                if len(r):
                    ax.plot(r.CR, r[ycol], "*", ms=11, color=COLORS[m], mec="k", mew=0.6)
            ax.set_xlabel("completion ratio (%)"), ax.set_ylabel(ylab), ax.grid(alpha=0.3)
    axes[0].set_title("lower-right is better"), axes[1].set_title("upper-right is better")
    axes[0].legend(fontsize=7)
    n_seq = df.seq.nunique()
    fig.suptitle(f"Trade-off as each method's main knob changes (mean over {n_seq} sequences; "
                 f"* = frozen setting)", y=1.02)
    save(fig, a.out, "tradeoff")


# ----------------------------------------------------------------------------- tables
LCOLS = [("accuracy_cm", "Acc.$\\downarrow$"), ("completion_ratio", "Comp.\\%$\\uparrow$"),
         ("contamination", "Contam.\\%$\\downarrow$"), ("revealed_recall", "Rev.\\%$\\uparrow$"),
         ("recovery_delay_frames", "Delay$\\downarrow$"), ("recovery_delay_median_frames", "Delay med.$\\downarrow$")]


def _fmt(v):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"


def table_ablation(a):
    names = ["ours", "abl_no_seen_through", "abl_occ_negative", "abl_no_conf", "abl_no_dynmask", "abl_offline"]
    rows = []
    for n in names:
        ms = [json.load(open(p)) for p in glob.glob(os.path.join(a.results_root, n, "*", "metrics.json"))]
        ms = [m for m in ms if "rgbd_bonn_static" not in m.get("pred", "")]
        if ms:
            rows.append((n, {k: np.nanmean([m.get(k, np.nan) for m in ms]) for k, _ in LCOLS}, len(ms)))
    if not rows:
        return
    L = ["\\begin{table}[t]", "\\centering", "\\small", "\\begin{tabular}{l" + "c" * len(LCOLS) + "}",
         "\\toprule", "Variant & " + " & ".join(h for _, h in LCOLS) + " \\\\", "\\midrule"]
    for n, m, k in rows:
        L.append(f"{NAMES.get(n, n)} & " + " & ".join(_fmt(m[c]) for c, _ in LCOLS) + " \\\\")
        if n == "ours":
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}",
          f"\\caption{{Ablations of the visibility rule (mean over {rows[0][2]} sequences). "
          "Each row changes one component of the full method; all other settings are frozen.}",
          "\\label{tab:ablations}", "\\end{table}"]
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "ablation_table.tex"), "w").write("\n".join(L) + "\n")
    print("wrote", os.path.join(a.out, "ablation_table.tex"))
    for n, m, k in rows:
        print(f"  {n:>22s} " + "  ".join(f"{c[:10]}={m[c]:.2f}" for c, _ in LCOLS))


def table_sweeps(a):
    df = load_sweeps(a.csv)
    if df is None:
        return
    frozen = frozen_params(a.frozen)
    L = []
    for m in ["temporal_voting", "native_masking", "mask_aggregation", "ours"]:
        g = tradeoff_curve(df, m, frozen)
        if g is None or g.empty:
            continue
        knob, lab = KNOBS[m][1], KNOBS[m][2]
        L += [f"% {NAMES[m]}: sweep of {knob}", "\\begin{tabular}{lcccc}", "\\toprule",
              f"{lab} & Comp.\\% & Contam.\\% & Rev.\\% & F \\\\", "\\midrule"]
        for _, r in g.iterrows():
            F = 2 * r.CR * (100 - r.C) / (r.CR + 100 - r.C)
            L.append(f"{r[f'p_{knob}']:g} & {r.CR:.1f} & {r.C:.1f} & {r.rev:.1f} & {F:.1f} \\\\")
        L += ["\\bottomrule", "\\end{tabular}", ""]
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "sweep_tables.tex"), "w").write("\n".join(L))
    print("wrote", os.path.join(a.out, "sweep_tables.tex"))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["maps", "timestrip", "delay", "tradeoff", "tables", "all"])
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--cache-root")
    ap.add_argument("--gt-dir", default="gt")
    ap.add_argument("--seq", nargs="*")
    ap.add_argument("--methods", nargs="*", default=ORDER)
    ap.add_argument("--csv", nargs="*", default=[])
    ap.add_argument("--frozen")
    ap.add_argument("--back", type=float, default=1.0, help="m to pull the virtual camera back (maps)")
    ap.add_argument("--out", default="figures/out")
    a = ap.parse_args()

    seqs = [seqname(s) for s in a.seq] if a.seq else sorted(
        {os.path.basename(os.path.dirname(p)) for m in a.methods
         for p in glob.glob(os.path.join(a.results_root, m, "*", "static.ply"))})
    seqs = [s for s in seqs if os.path.exists(os.path.join(a.gt_dir, s + ".npz"))]
    if a.what in ("maps", "all"):
        for s in seqs:
            fig_maps(a, s)
    if a.what in ("timestrip", "all"):
        for s in seqs:
            fig_timestrip(a, s)
    if a.what in ("delay", "all"):
        fig_delay(a, seqs)
        if a.what == "all" or len(seqs) > 1:
            for s in seqs:
                fig_delay(a, [s])
    if a.what in ("tradeoff", "all"):
        fig_tradeoff(a)
    if a.what in ("tables", "all"):
        table_ablation(a)
        table_sweeps(a)


if __name__ == "__main__":
    main()
