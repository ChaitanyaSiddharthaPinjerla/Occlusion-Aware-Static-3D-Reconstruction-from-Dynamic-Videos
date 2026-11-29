"""Role D baselines as admission rules for the shared fusion module (fusion/).

Every baseline runs through exactly the same fuse() as ours (same voxel grid, same
back-projection, same Sim(3), same candidate voxels); only the admission rule differs.

    native_masking    a voxel enters the map once >= min_hits static-masked pixels with
                      confidence above the threshold land in it. Never removed.
                      (The confidence threshold is applied at back-projection time:
                      run.py sets fusion conf_min = conf_rel * per-sequence median conf.)
    temporal_voting   a voxel enters the map once it has been hit by static-masked pixels in
                      >= k frames (and, optionally, in >= min_ratio of the frames it was in view).
                      Causal: the decision at frame t only uses frames <= t.
    mask_aggregation  DAS3R-style, offline. (a) 2D: each frame's dynamic mask is the union of the
                      masks of its +-w neighbours, dilated by r px (mask_agg.py builds that cache);
                      (b) 3D: over the WHOLE video, any voxel that dynamic-masked pixels landed in
                      for >= dyn_frac of its hit frames is dynamic for the whole video, and is
                      removed with a `dilate`-voxel margin (run.py, needs voxel keys).
                      Decided once after the last frame.
"""
import numpy as np

from fusion.rules import UNOBSERVED, Rule, register


@register
class NativeMasking(Rule):
    name = "native_masking"

    def __init__(self, min_hits=1):
        super().__init__(min_hits=min_hits)
        self.min_hits = int(min_hits)
        self.acc = np.zeros(0, bool)
        self.n_hit = np.zeros(0, np.int32)

    def grow(self, n):
        self.acc = self._grow(self.acc, n, False)
        self.n_hit = self._grow(self.n_hit, n, 0)

    def update(self, obs):
        self.n_hit += obs.hits_static > 0
        self.acc |= obs.hits_static >= self.min_hits
        return self.acc

    def extra_log(self):
        return dict(n_hit_frames=self.n_hit)


@register
class TemporalVoting(Rule):
    name = "temporal_voting"

    def __init__(self, k=5, min_ratio=0.0):
        super().__init__(k=k, min_ratio=min_ratio)
        self.k, self.min_ratio = int(k), float(min_ratio)
        self.votes = np.zeros(0, np.int32)    # frames with >= 1 static-masked hit
        self.in_view = np.zeros(0, np.int32)  # frames the voxel projected inside the image with valid depth

    def grow(self, n):
        self.votes = self._grow(self.votes, n, 0)
        self.in_view = self._grow(self.in_view, n, 0)

    def update(self, obs):
        self.votes += obs.hits_static > 0
        self.in_view += obs.case != UNOBSERVED
        ok = self.votes >= self.k
        if self.min_ratio > 0:
            ok &= self.votes >= self.min_ratio * np.maximum(self.in_view, 1)
        return ok

    def extra_log(self):
        return dict(votes=self.votes, in_view=self.in_view)


@register
class MaskAggregation(Rule):
    """Collects per-voxel static / dynamic hit-frame counts. The offline 3D decision needs the
    voxel keys, so it is made in run.py (decide_mask_aggregation) from the logged counters;
    finalize() here gives the same answer without the spatial margin (dilate=0)."""
    name = "mask_aggregation"
    causal = False

    def __init__(self, dyn_frac=0.0, dilate=1, min_static=1):
        super().__init__(dyn_frac=dyn_frac, dilate=dilate, min_static=min_static)
        self.dyn_frac, self.dilate, self.min_static = float(dyn_frac), int(dilate), int(min_static)
        self.n_stat = np.zeros(0, np.int32)
        self.n_dyn = np.zeros(0, np.int32)

    def grow(self, n):
        self.n_stat = self._grow(self.n_stat, n, 0)
        self.n_dyn = self._grow(self.n_dyn, n, 0)

    def update(self, obs):
        self.n_stat += obs.hits_static > 0
        self.n_dyn += obs.hits_dyn > 0
        return np.zeros(len(self.n_stat), bool)   # offline: nothing is in the map until the end

    def dynamic(self):
        tot = np.maximum(self.n_stat + self.n_dyn, 1)
        return (self.n_dyn > 0) & (self.n_dyn >= self.dyn_frac * tot)

    def finalize(self, obs_last):
        return (self.n_stat >= self.min_static) & ~self.dynamic()

    def extra_log(self):
        return dict(n_stat=self.n_stat, n_dyn=self.n_dyn)
