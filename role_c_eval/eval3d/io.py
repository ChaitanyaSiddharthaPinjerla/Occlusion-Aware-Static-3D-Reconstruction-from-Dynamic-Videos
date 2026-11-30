"""File I/O: PLY clouds, Bonn/TUM sequences, the shared MonST3R cache format."""
import json
import os
import re

import numpy as np
from PIL import Image

from .geometry import BONN_HW, BONN_K, CONVENTIONS, tum_to_mats

# ---------------------------------------------------------------------------
# PLY
# ---------------------------------------------------------------------------
_PLY_TYPES = {"char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
              "short": "i2", "ushort": "u2", "int16": "i2", "uint16": "u2",
              "int": "i4", "uint": "u4", "int32": "i4", "uint32": "u4",
              "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def _read_ply_header(f):
    fmt, n_vertex, props, in_vertex = None, 0, [], False
    first = f.readline().strip()
    if first != b"ply":
        raise ValueError("not a PLY file")
    while True:
        line = f.readline()
        if not line:
            raise ValueError("PLY header has no end_header")
        tok = line.decode("ascii", "ignore").split()
        if not tok:
            continue
        if tok[0] == "format":
            fmt = tok[1]
        elif tok[0] == "element":
            in_vertex = tok[1] == "vertex"
            if in_vertex:
                n_vertex = int(tok[2])
        elif tok[0] == "property" and in_vertex:
            if tok[1] == "list":
                raise ValueError("list properties on vertices are not supported")
            props.append((tok[2], _PLY_TYPES[tok[1]]))
        elif tok[0] == "end_header":
            return fmt, n_vertex, props, f.tell()


def iter_ply_xyz(path, chunk=5_000_000):
    """Yield (n, 3) float64 xyz chunks. Works for huge ASCII PLYs (the Bonn scan)."""
    with open(path, "rb") as f:
        fmt, n, props, offset = _read_ply_header(f)
    if n == 0:          # empty map (e.g. a setting rejected every voxel)
        return
    names = [p[0] for p in props]
    ix = [names.index(c) for c in ("x", "y", "z")]
    if fmt == "ascii":
        try:
            import pandas as pd
            with open(path, "rb") as f:
                f.seek(offset)
                for df in pd.read_csv(f, sep=r"\s+", header=None, usecols=ix, nrows=n,
                                      chunksize=chunk, dtype=np.float64, engine="c"):
                    yield df[ix].to_numpy()
        except ImportError:
            with open(path, "rb") as f:
                f.seek(offset)
                while True:
                    lines = [f.readline() for _ in range(chunk)]
                    lines = [l for l in lines if l.strip()]
                    if not lines:
                        break
                    yield np.loadtxt(lines, usecols=ix, ndmin=2)
    else:
        endian = "<" if "little" in fmt else ">"
        dt = np.dtype([(nm, endian + t) for nm, t in props])
        data = np.memmap(path, dtype=dt, mode="r", offset=offset, shape=(n,))
        for s in range(0, n, chunk):
            d = data[s:s + chunk]
            yield np.stack([d["x"], d["y"], d["z"]], axis=1).astype(np.float64)


def read_ply(path):
    chunks = list(iter_ply_xyz(path))
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3))


def write_ply(path, P, colors=None):
    """Binary little-endian PLY, float32 xyz (+ uchar rgb)."""
    P = np.asarray(P, dtype=np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(P)}",
              "property float x", "property float y", "property float z"]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header.append("end_header")
    arr = np.empty(len(P), dtype=fields)
    arr["x"], arr["y"], arr["z"] = P[:, 0], P[:, 1], P[:, 2]
    if colors is not None:
        c = np.broadcast_to(np.asarray(colors, dtype=np.uint8), (len(P), 3))
        arr["red"], arr["green"], arr["blue"] = c[:, 0], c[:, 1], c[:, 2]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(arr.tobytes())


def load_points(path):
    """Load .ply / .npy / .npz (key 'points') point clouds."""
    if path.endswith(".npy"):
        return np.load(path).astype(np.float64)[:, :3]
    if path.endswith(".npz"):
        return np.load(path)["points"].astype(np.float64)[:, :3]
    return read_ply(path)


# ---------------------------------------------------------------------------
# TUM / Bonn sequences
# ---------------------------------------------------------------------------
def read_tum_list(path):
    """rgb.txt / depth.txt: 'timestamp filename' lines -> (timestamps, filenames)."""
    ts, names = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tok = line.split()
            ts.append(float(tok[0]))
            names.append(tok[1])
    return np.array(ts), names


def read_tum_traj(path):
    """groundtruth.txt: 'timestamp tx ty tz qx qy qz qw' -> (timestamps, (N,4,4))."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append([float(x) for x in line.split()[:8]])
    rows = np.array(rows)
    return rows[:, 0], tum_to_mats(rows[:, 1:8])


def nearest(ts_query, ts_ref):
    """Index into ts_ref of the nearest timestamp for each query, plus |dt|."""
    ts_query = np.atleast_1d(ts_query)
    order = np.argsort(ts_ref)
    ref = ts_ref[order]
    j = np.clip(np.searchsorted(ref, ts_query), 1, len(ref) - 1)
    left, right = ref[j - 1], ref[j]
    pick = np.where(np.abs(ts_query - left) <= np.abs(right - ts_query), j - 1, j)
    return order[pick], np.abs(ref[pick] - ts_query)


def read_depth_png(path, scale):
    return np.asarray(Image.open(path), dtype=np.float32) / scale


class BonnSequence:
    """A Bonn (or TUM) sequence folder: rgb.txt, depth.txt, groundtruth.txt, rgb/, depth/.

    Frame i is the i-th RGB image. Each frame gets the nearest depth image and
    the nearest ground-truth pose, converted to the scan frame by `convention`.
    """

    def __init__(self, root, depth_scale=5000.0, convention="bonn_official",
                 K=None, max_dt=0.05, fix=None):
        self.root = root
        self.name = os.path.basename(os.path.normpath(root))
        self.depth_scale = depth_scale
        self.convention = convention
        # optional rigid correction from diagnose_alignment.py --save-fix
        self.T_fix = np.array(json.load(open(fix))["T_fix"]) if fix else np.eye(4)
        self.K = BONN_K.copy() if K is None else np.asarray(K, dtype=np.float64)
        self.rgb_ts, self.rgb_files = read_tum_list(os.path.join(root, "rgb.txt"))
        d_ts, d_files = read_tum_list(os.path.join(root, "depth.txt"))
        g_ts, g_T = read_tum_traj(os.path.join(root, "groundtruth.txt"))
        di, ddt = nearest(self.rgb_ts, d_ts)
        gi, gdt = nearest(self.rgb_ts, g_ts)
        self.depth_files = [d_files[i] for i in di]
        self.T_raw = g_T[gi]
        self.ok = (ddt < max_dt) & (gdt < max_dt)
        first = os.path.join(root, self.depth_files[0])
        self.H, self.W = np.asarray(Image.open(first)).shape[:2] if os.path.exists(first) else BONN_HW

    def __len__(self):
        return len(self.rgb_ts)

    def pose_scan(self, i):
        return self.T_fix @ CONVENTIONS[self.convention](self.T_raw[i])

    def depth(self, i):
        return read_depth_png(os.path.join(self.root, self.depth_files[i]), self.depth_scale)

    def rgb_path(self, i):
        return os.path.join(self.root, self.rgb_files[i])

    def indices_from_ids(self, ids):
        """Map frame ids (timestamps, filenames or integer indices) to frame indices."""
        out = []
        for tok in ids:
            tok = os.path.basename(str(tok).strip())
            stem = re.sub(r"\.(png|jpg|jpeg|npy)$", "", tok, flags=re.I)
            if re.fullmatch(r"\d+", stem) and len(stem) < 9:  # plain index
                out.append(int(stem))
            else:
                out.append(int(nearest(float(stem), self.rgb_ts)[0][0]))
        return np.array(out, dtype=np.int64)

    def select(self, frame_ids_file=None, start=0, stride=1, num=None):
        if frame_ids_file:
            with open(frame_ids_file) as f:
                ids = [l.split()[-1] for l in f if l.strip() and not l.startswith("#")]
            return self.indices_from_ids(ids)
        idx = np.arange(start, len(self), stride)
        idx = idx[self.ok[idx]]
        return idx[:num] if num else idx


# ---------------------------------------------------------------------------
# Shared cache format (see README)
# ---------------------------------------------------------------------------
def load_poses_txt(path):
    """poses.txt: 16 numbers per line (row-major 4x4 cam-to-world), or 12 (3x4),
    or TUM 'ts tx ty tz qx qy qz qw' (8) / 'tx ty tz qx qy qz qw' (7)."""
    rows = [list(map(float, l.split())) for l in open(path)
            if l.strip() and not l.startswith("#")]
    n = len(rows[0])
    A = np.array(rows)
    if n == 16:
        return A.reshape(-1, 4, 4)
    if n == 12:
        T = np.tile(np.eye(4), (len(A), 1, 1))
        T[:, :3, :] = A.reshape(-1, 3, 4)
        return T
    if n == 8:
        return tum_to_mats(A[:, 1:])
    if n == 7:
        return tum_to_mats(A)
    raise ValueError(f"cannot parse poses with {n} columns: {path}")


def save_poses_txt(path, T):
    np.savetxt(path, np.asarray(T).reshape(len(T), 16), fmt="%.8f")


def read_frame_ids(path):
    with open(path) as f:
        return [l.split()[-1] for l in f if l.strip() and not l.startswith("#")]


def load_sim3(path):
    with open(path) as f:
        d = json.load(f)
    return float(d["scale"]), np.array(d["R"]), np.array(d["t"])


def save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
