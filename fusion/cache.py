"""Reader for the shared cache format (cache/{dataset}/{seq}/).

    rgb_XXXX.png  depth_XXXX.npy  conf_XXXX.npy  dynmask_XXXX.png (255 = dynamic)
    (Role A's cache also has conf_cleaned_XXXX.npy (-inf = removed by MonST3R's cleaning)
     and dynmask_enlarged_XXXX.png; pick them with conf_name / mask_name.)
    poses.txt     camera-to-world 4x4 per frame (16 numbers per line, row-major)
    intrinsics.npy (N,3,3) or (3,3)
    frame_ids.txt one id per frame; frame index t = line number (0-based)
    sim3.json     {"scale", "R", "t"}:  p_scan = scale * R @ p_cache + t

Everything the fusion module needs per frame is returned by `Cache.frame(t)`:
depth and the camera->scan transform `A = Sim3 @ T_c2w`. A is a general 4x4
(it may contain scale: Sim(3) for MonST3R, and the Bonn T_m matrix in the fake
cache has a uniform scale of ~1.06). `metres_per_unit` converts camera-frame
depth units to scan-frame metres, so tolerances can be set in metres.
"""
import json
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image


def load_poses(path):
    rows = [list(map(float, l.split())) for l in open(path)
            if l.strip() and not l.startswith("#")]
    A = np.asarray(rows, dtype=np.float64)
    if A.shape[1] == 16:
        return A.reshape(-1, 4, 4)
    if A.shape[1] == 12:
        T = np.tile(np.eye(4), (len(A), 1, 1))
        T[:, :3, :] = A.reshape(-1, 3, 4)
        return T
    raise ValueError(f"{path}: expected 16 (or 12) numbers per line, got {A.shape[1]}")


def load_sim3(path):
    S = np.eye(4)
    if not os.path.exists(path):
        return S, 1.0
    d = json.load(open(path))
    s, R, t = float(d["scale"]), np.asarray(d["R"], float), np.asarray(d["t"], float)
    S[:3, :3] = s * R
    S[:3, 3] = t
    return S, s


@dataclass
class Frame:
    t: int
    depth: np.ndarray        # (H,W) float32, camera depth units, 0 = invalid
    conf: np.ndarray         # (H,W) float32
    dyn: np.ndarray          # (H,W) bool, True = dynamic
    K: np.ndarray            # (3,3)
    A: np.ndarray            # (4,4) camera -> scan frame
    A_inv: np.ndarray        # (4,4) scan frame -> camera
    m: float                 # scan metres per camera depth unit
    rgb: np.ndarray = None   # (H,W,3) uint8 or None


def canon(seq):
    """Sequence name used for results/ and GT files: rgbd_bonn_<seq>."""
    seq = os.path.basename(os.path.normpath(seq))
    return seq if seq.startswith("rgbd_") else "rgbd_bonn_" + seq


def cache_dir_for(cache_root, seq):
    """Accepts both `balloon/` (Role A) and `rgbd_bonn_balloon/` (fake cache) folder names."""
    for d in (seq, canon(seq), canon(seq).replace("rgbd_bonn_", "", 1)):
        if os.path.isdir(os.path.join(cache_root, d)):
            return os.path.join(cache_root, d)
    raise FileNotFoundError(f"no cache folder for {seq} in {cache_root}")


# Bonn's calibrated intrinsics at 640x480 (same values as role_c_eval/eval3d/geometry.py BONN_K)
BONN_K = np.array([[542.822841, 0.0, 315.593520],
                   [0.0, 542.576870, 237.756098],
                   [0.0, 0.0, 1.0]])
BONN_HW = (480, 640)


def load_intrinsics(spec, H, W):
    """spec: "bonn" (Bonn calibration rescaled to HxW) or a .npy path ((3,3) or (N,3,3), at HxW)."""
    if spec == "bonn":
        K = BONN_K.copy()
        K[0] *= W / BONN_HW[1]
        K[1] *= H / BONN_HW[0]
        return K
    return np.load(spec).astype(np.float64)


def find_sim3(cache_dir, sim3_root=None):
    """sim3.json to use. With sim3_root (e.g. scan-frame fits written outside the read-only
    cache), looks for <root>/<seq>/sim3.json or <root>/<seq>.json, with <seq> = balloon or
    rgbd_bonn_balloon."""
    if sim3_root:
        name = os.path.basename(os.path.normpath(cache_dir))
        short = canon(name).replace("rgbd_bonn_", "", 1)
        for n in dict.fromkeys((name, canon(name), short)):
            for c in (os.path.join(sim3_root, n, "sim3.json"), os.path.join(sim3_root, n + ".json")):
                if os.path.exists(c):
                    return c
        raise FileNotFoundError(f"no sim3 for {name} under {sim3_root}")
    return os.path.join(cache_dir, "sim3.json")


class Cache:
    def __init__(self, cache_dir, load_rgb=False, conf_name="conf", mask_name="dynmask", sim3_root=None,
                 intrinsics=None):
        self.dir = cache_dir
        self.name = os.path.basename(os.path.normpath(cache_dir))
        self.conf_name, self.mask_name = conf_name, mask_name
        self.poses = load_poses(os.path.join(cache_dir, "poses.txt"))
        self.sim3_path = find_sim3(cache_dir, sim3_root)
        self.S, self.sim3_scale = load_sim3(self.sim3_path)
        K = np.load(os.path.join(cache_dir, "intrinsics.npy")).astype(np.float64)
        self.intrinsics = intrinsics          # None = the cache's own (MonST3R's estimate)
        if intrinsics:
            H, W = np.load(self._p("depth", 0, "npy"), mmap_mode="r").shape[:2]
            K = load_intrinsics(intrinsics, H, W)
        self.K = np.broadcast_to(K, (len(self.poses), 3, 3)) if K.ndim == 2 else K
        with open(os.path.join(cache_dir, "frame_ids.txt")) as f:
            self.frame_ids = [l.split()[-1] for l in f if l.strip() and not l.startswith("#")]
        self.n = len(self.poses)
        if len(self.frame_ids) != self.n or len(self.K) != self.n:
            raise ValueError(f"{cache_dir}: {self.n} poses, {len(self.frame_ids)} frame ids, "
                             f"{len(self.K)} intrinsics")
        self.load_rgb = load_rgb

    def __len__(self):
        return self.n

    def _p(self, stem, t, ext):
        return os.path.join(self.dir, f"{stem}_{t:04d}.{ext}")

    def frame(self, t):
        D = np.load(self._p("depth", t, "npy")).astype(np.float32)
        D[~np.isfinite(D)] = 0
        cp = self._p(self.conf_name, t, "npy")
        if not os.path.exists(cp) and self.conf_name != "conf":
            raise FileNotFoundError(cp)
        C = np.load(cp).astype(np.float32) if os.path.exists(cp) else np.ones_like(D)
        bad = ~np.isfinite(C)            # conf_cleaned: -inf = point removed by MonST3R's cleaning
        D[bad], C[bad] = 0, 0            # treat as no measurement (no candidates, no evidence)
        mp = self._p(self.mask_name, t, "png")
        if not os.path.exists(mp) and self.mask_name != "dynmask":
            raise FileNotFoundError(mp)
        M = (np.asarray(Image.open(mp)) > 127) if os.path.exists(mp) else np.zeros(D.shape, bool)
        if M.ndim == 3:
            M = M[..., 0]
        if M.shape != D.shape:  # e.g. mask saved at a different resolution
            M = np.asarray(Image.fromarray(M.astype(np.uint8) * 255).resize(
                (D.shape[1], D.shape[0]), Image.NEAREST)) > 127
        A = self.S @ self.poses[t]
        m = float(abs(np.linalg.det(A[:3, :3])) ** (1.0 / 3.0))
        rgb = None
        if self.load_rgb and os.path.exists(self._p("rgb", t, "png")):
            rgb = np.asarray(Image.open(self._p("rgb", t, "png")).convert("RGB"))
            if rgb.shape[:2] != D.shape:
                rgb = np.asarray(Image.fromarray(rgb).resize((D.shape[1], D.shape[0])))
        return Frame(t, D, C, M, self.K[t], A, np.linalg.inv(A), m, rgb)

    def conf_median(self, sample=10):
        """Median confidence over valid pixels of a few frames (for normalising MonST3R conf)."""
        ts = np.linspace(0, self.n - 1, min(sample, self.n)).astype(int)
        vals = []
        for t in ts:
            D = np.load(self._p("depth", t, "npy"))
            cp = self._p(self.conf_name, t, "npy")
            if not os.path.exists(cp):
                return 1.0
            C = np.load(cp)
            vals.append(C[(D > 0) & np.isfinite(D) & np.isfinite(C)])
        v = np.concatenate(vals)
        return float(np.median(v)) if len(v) else 1.0
