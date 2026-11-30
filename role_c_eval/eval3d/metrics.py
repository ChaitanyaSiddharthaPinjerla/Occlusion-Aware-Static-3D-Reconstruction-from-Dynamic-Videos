"""The 7 proposal metrics.

P      = reconstructed static cloud (scan frame, metres)
G      = laser-scanned reference (cropped to the region around the sequence)
G_obs  = reference points visible in >= 1 evaluated frame
R      = revealed points (hidden by a moving object first, visible later)
d(x,S) = distance from x to the nearest point of S;  tau = 5 cm

accuracy_cm          mean_p d(p, G)                       lower is better
completion_cm        mean_q d(q, P),  q in G_obs          lower is better
completion_ratio     % of G_obs with d(q, P) < tau        higher is better
contamination        % of P with d(p, G) > tau            lower is better
revealed_recall      % of R with d(r, P) < tau            higher is better
recovery_delay       mean frames between r first visible  lower is better
                     and acceptance of its nearest voxel
runtime              reported by the fusion code, copied through if given
"""
import numpy as np
from scipy.spatial import cKDTree

NAN = float("nan")

# Metrics that depend on the distance threshold; also stored as <name>_<k>cm for every extra tau.
TAU_METRICS = ("completion_ratio", "contamination", "revealed_recall")

# name -> (label for tables, True if higher is better)
METRICS = {
    "accuracy_cm": ("Acc. (cm)", False),
    "completion_cm": ("Comp. (cm)", False),
    "completion_ratio": ("Comp. ratio (%)", True),
    "contamination": ("Contam. (%)", False),
    "contamination_10cm": ("Contam. 10cm (%)", False),
    "revealed_recall": ("Rev. recall (%)", True),
    "recovery_delay_frames": ("Rec. delay mean (fr)", False),
    "recovery_delay_median_frames": ("Rec. delay med. (fr)", False),
    "runtime_s_per_frame": ("Runtime (s/fr)", False),
}


def _accept_points(accept_log):
    """Voxel centres + acceptance frames from accept_log.npz (see README)."""
    a = accept_log
    if "xyz" in a:
        xyz = np.asarray(a["xyz"], dtype=np.float64)
    else:
        vs = float(a["voxel_size"])
        xyz = (np.asarray(a["voxel_key"], dtype=np.float64) + 0.5) * vs
    acc = np.asarray(a["accept_frame"]).astype(np.int64)
    keep = acc >= 0
    if "final_state" in a:
        fs = np.asarray(a["final_state"])
        keep &= (fs == 1) if fs.dtype.kind in "iub" else (fs.astype(str) == "accepted")
    return xyz[keep], acc[keep]


def evaluate_points(P, gt, tau=0.05, accept_log=None, runtime=None, extra_taus=(0.05, 0.10, 0.20)):
    """P: (N,3) cloud. gt: dict / npz from prepare_sequence_gt.py.
    The plain keys use `tau`; completion_ratio / contamination / revealed_recall are also
    stored for every value in extra_taus as e.g. contamination_10cm."""
    G = np.asarray(gt["points"], dtype=np.float64)
    obs = np.asarray(gt["observed"], bool)
    rev = np.asarray(gt["revealed"], bool)
    fv = np.asarray(gt["first_visible"])[rev]
    G_obs, R = G[obs], G[rev]
    m = dict(n_pred=int(len(P)), n_gt_observed=int(len(G_obs)), n_revealed=int(len(R)), tau_m=tau)
    if len(P) == 0:     # empty map: nothing recovered (completion / recall 0), accuracy undefined
        m.update({k: NAN for k in METRICS})
        m.update(completion_ratio=0.0, revealed_recall=0.0 if len(R) else NAN)
        for tt in extra_taus:
            k = f"{round(tt * 100)}cm"
            m.update({f"completion_ratio_{k}": 0.0, f"revealed_recall_{k}": 0.0 if len(R) else NAN,
                      f"contamination_{k}": NAN})
        m["runtime_s_per_frame"] = NAN if runtime is None else float(runtime)
        return m

    dP, _ = cKDTree(G).query(P, workers=-1)
    tP = cKDTree(P)
    dO, _ = tP.query(G_obs, workers=-1)
    m["accuracy_cm"] = float(dP.mean() * 100)
    m["accuracy_median_cm"] = float(np.median(dP) * 100)
    m["completion_cm"] = float(dO.mean() * 100)
    m["completion_median_cm"] = float(np.median(dO) * 100)
    m["completion_ratio"] = float((dO < tau).mean() * 100)
    m["contamination"] = float((dP > tau).mean() * 100)
    m["chamfer_cm"] = (m["accuracy_cm"] + m["completion_cm"]) / 2
    dR_all = tP.query(R, workers=-1)[0] if len(R) else None
    for tt in extra_taus:
        k = f"{round(tt * 100)}cm"
        m[f"completion_ratio_{k}"] = float((dO < tt).mean() * 100)
        m[f"contamination_{k}"] = float((dP > tt).mean() * 100)
        m[f"revealed_recall_{k}"] = float((dR_all < tt).mean() * 100) if dR_all is not None else NAN

    if len(R):
        dR, _ = tP.query(R, workers=-1)
        m["revealed_recall"] = float((dR < tau).mean() * 100)
    else:
        m["revealed_recall"] = NAN

    m["recovery_delay_frames"] = NAN
    m["recovery_delay_median_frames"] = NAN
    if accept_log is not None and len(R):
        A, acc = _accept_points(accept_log)
        if len(A):
            dA, ia = cKDTree(A).query(R, workers=-1)
            hit = dA < tau
            if hit.any():
                delay = np.clip(acc[ia[hit]] - fv[hit], 0, None)
                m["recovery_delay_frames"] = float(delay.mean())
                m["recovery_delay_median_frames"] = float(np.median(delay))
                m["n_revealed_accepted"] = int(hit.sum())
    m["runtime_s_per_frame"] = NAN if runtime is None else float(runtime)
    return m
