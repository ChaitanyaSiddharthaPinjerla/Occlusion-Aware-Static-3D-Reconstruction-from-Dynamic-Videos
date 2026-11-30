"""Mask aggregation, 2D stage (DAS3R-style "aggregate the dynamic masks across frames, then fuse"):

    M'_t = dilate_r( OR_{|t'-t| <= w} M_t' )

Done in memory (no copy of the cache on disk: the class scratch has a file-count limit).
`aggregated_masks(cache_dir, w, r)` patches fusion.fuse's Cache for the duration of a `with`
block, so fuse() sees the aggregated masks and nothing else changes.

    with aggregated_masks("cache/bonn/rgbd_bonn_balloon", w=2, r=5) as spf:
        out, info = fuse("cache/bonn/rgbd_bonn_balloon", "mask_aggregation", params)
"""
import contextlib
import os
import time

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

import fusion.fuse as _fuse
from fusion.cache import Cache


def _load_mask(cache_dir, t, shape, mask_name="dynmask"):
    p = os.path.join(cache_dir, f"{mask_name}_{t:04d}.png")
    if not os.path.exists(p):
        return np.zeros(shape, bool)
    M = np.asarray(Image.open(p))
    M = M[..., 0] if M.ndim == 3 else M
    M = M > 127
    if M.shape != shape:
        M = np.asarray(Image.fromarray(M.astype(np.uint8) * 255).resize((shape[1], shape[0]), Image.NEAREST)) > 127
    return M


def compute_aggregated(cache_dir, w, r, mask_name="dynmask"):
    """(n,H,W) bool aggregated masks, and seconds per frame spent (mask I/O included)."""
    t0 = time.perf_counter()
    n = sum(1 for l in open(os.path.join(cache_dir, "frame_ids.txt")) if l.strip() and not l.startswith("#"))
    shape = np.load(os.path.join(cache_dir, "depth_0000.npy"), mmap_mode="r").shape
    masks = np.stack([_load_mask(cache_dir, t, shape, mask_name) for t in range(n)])
    st = np.ones((2 * r + 1, 2 * r + 1), bool) if r > 0 else None
    out = np.empty_like(masks)
    for t in range(n):
        M = masks[max(0, t - w): t + w + 1].any(0)
        out[t] = binary_dilation(M, structure=st) if st is not None else M
    return out, (time.perf_counter() - t0) / n


@contextlib.contextmanager
def aggregated_masks(cache_dir, w=2, r=5, mask_name="dynmask"):
    masks, spf = compute_aggregated(cache_dir, w, r, mask_name)
    target = os.path.abspath(cache_dir)

    class AggCache(Cache):
        def frame(self, t):
            fr = super().frame(t)
            if os.path.abspath(self.dir) == target:
                fr.dyn = masks[t]
            return fr

    orig = _fuse.Cache
    _fuse.Cache = AggCache
    try:
        yield spf
    finally:
        _fuse.Cache = orig
