"""Admission rules. A rule only decides which candidate voxels are in the map;
the fusion module (fuse.py) does everything else (voxelising, projecting,
classifying, logging), so baselines differ from ours in the rule alone.

Writing a new rule
------------------
    class MyRule(Rule):
        name = "my_rule"
        def __init__(self, **params): ...
        def grow(self, n): ...                 # n = total voxel count; extend your arrays
        def update(self, obs): ...             # -> bool array (n,), True = in the map now
        def finalize(self, obs_last): ...      # optional; offline rules decide here

`obs` (an Observation, see below) gives, for EVERY voxel, what frame t says about it.
Per-voxel arrays are indexed by voxel row; rows never move, new voxels are appended.
"""
from dataclasses import dataclass

import numpy as np

UNOBSERVED, VISIBLE, OCCLUDED, SEEN_THROUGH = 0, 1, 2, 3
CASE_NAMES = {UNOBSERVED: "unobserved", VISIBLE: "visible",
              OCCLUDED: "occluded", SEEN_THROUGH: "seen_through"}


@dataclass
class Observation:
    t: int                   # frame index (position in frame_ids.txt)
    n_frames: int
    case: np.ndarray         # (n,) int8, one of the four cases above
    weight: np.ndarray       # (n,) float32, normalised confidence of the pixel the voxel hits (0 if unobserved)
    dyn: np.ndarray          # (n,) bool, that pixel is dynamic-masked
    is_new: np.ndarray       # (n,) bool, voxel was created in this frame
    hits_static: np.ndarray  # (n,) int32, static-masked pixels whose 3D point fell in the voxel this frame
    hits_dyn: np.ndarray     # (n,) int32, same for dynamic-masked pixels
    frame: object            # the raw fusion.cache.Frame, for rules that need images


class Rule:
    name = "rule"
    causal = True

    def __init__(self, **params):
        self.params = params

    def grow(self, n):
        raise NotImplementedError

    def update(self, obs):
        raise NotImplementedError

    def finalize(self, obs_last):
        return None  # None = keep the state from the last update()

    def extra_log(self):
        """Extra per-voxel arrays to save in accept_log.npz (optional)."""
        return {}

    @staticmethod
    def _grow(arr, n, fill):
        if len(arr) >= n:
            return arr
        return np.concatenate([arr, np.full(n - len(arr), fill, dtype=arr.dtype)])


class NativeMasking(Rule):
    """Baseline reference: a voxel is in the map once a static-masked pixel's 3D point
    lands in it (no projection test, no tolerance). Never removed. (Thirulok owns the baselines;
    this is here as the minimal example of the interface and as a sanity check.)"""
    name = "native_masking"

    def __init__(self, min_hits=1):
        super().__init__(min_hits=min_hits)
        self.min_hits = min_hits
        self.acc = np.zeros(0, bool)

    def grow(self, n):
        self.acc = self._grow(self.acc, n, False)

    def update(self, obs):
        self.acc |= obs.hits_static >= self.min_hits
        return self.acc


class VisibilityRule(Rule):
    """Ours: visible / occluded / seen-through evidence (Role B in the work split).

    Evidence per frame, with w = pixel confidence weight:
        visible, static pixel      +w
        visible, dynamic pixel     +w_dyn * w        (w_dyn ~ 0)
        occluded                   -lam_occ * w      (0 in ours; >0 = "voting-like" ablation)
        seen-through               -lam * w
        unobserved                 0
    score is clamped to [score_min, score_max] so a surface that was seen for a long
    time can still be removed quickly once rays start passing through it (as in
    log-odds occupancy mapping).

    Admit when score >= theta, n_vis >= k_min and n_seen / (n_vis + n_seen) < rho.
    Remove when score < theta_low.
    """
    name = "ours"

    DEFAULTS = dict(theta=3.0, theta_low=1.0, k_min=3, rho=0.3, lam=1.0, lam_occ=0.0,
                    w_dyn=0.0, score_min=-5.0, score_max=10.0,
                    use_dynmask=True, use_conf=True, use_seen_through=True)

    def __init__(self, **params):
        p = dict(self.DEFAULTS)
        unknown = set(params) - set(p)
        if unknown:
            raise ValueError(f"unknown VisibilityRule params: {sorted(unknown)}")
        p.update(params)
        super().__init__(**p)
        self.p = p
        self.score = np.zeros(0, np.float32)
        self.n_vis = np.zeros(0, np.int32)      # visible on a static pixel
        self.n_vis_dyn = np.zeros(0, np.int32)  # visible on a dynamic pixel
        self.n_occ = np.zeros(0, np.int32)
        self.n_seen = np.zeros(0, np.int32)
        self.acc = np.zeros(0, bool)

    def grow(self, n):
        g = self._grow
        self.score = g(self.score, n, 0.0)
        self.n_vis, self.n_vis_dyn = g(self.n_vis, n, 0), g(self.n_vis_dyn, n, 0)
        self.n_occ, self.n_seen = g(self.n_occ, n, 0), g(self.n_seen, n, 0)
        self.acc = g(self.acc, n, False)

    def update(self, obs):
        p = self.p
        w = obs.weight if p["use_conf"] else (obs.case != UNOBSERVED).astype(np.float32)
        dyn = obs.dyn if p["use_dynmask"] else np.zeros_like(obs.dyn)

        vis = obs.case == VISIBLE
        vis_s, vis_d = vis & ~dyn, vis & dyn
        occ = obs.case == OCCLUDED
        seen = (obs.case == SEEN_THROUGH) if p["use_seen_through"] else np.zeros_like(vis)

        ev = np.zeros(len(w), np.float32)
        ev[vis_s] = w[vis_s]
        ev[vis_d] = p["w_dyn"] * w[vis_d]
        ev[occ] = -p["lam_occ"] * w[occ]
        ev[seen] = -p["lam"] * w[seen]
        np.clip(self.score + ev, p["score_min"], p["score_max"], out=self.score)

        self.n_vis += vis_s
        self.n_vis_dyn += vis_d
        self.n_occ += occ
        self.n_seen += seen

        ratio = self.n_seen / np.maximum(self.n_vis + self.n_seen, 1)
        admit = ~self.acc & (self.score >= p["theta"]) & (self.n_vis >= p["k_min"]) & (ratio < p["rho"])
        remove = self.acc & (self.score < p["theta_low"])
        self.acc = (self.acc | admit) & ~remove
        return self.acc

    def extra_log(self):
        return dict(score=self.score, n_vis=self.n_vis, n_vis_dyn=self.n_vis_dyn,
                    n_occ=self.n_occ, n_seen=self.n_seen)


RULES = {r.name: r for r in (NativeMasking, VisibilityRule)}


def register(rule_cls):
    """Baselines can register themselves: fusion.rules.register(TemporalVoting)."""
    RULES[rule_cls.name] = rule_cls
    return rule_cls
