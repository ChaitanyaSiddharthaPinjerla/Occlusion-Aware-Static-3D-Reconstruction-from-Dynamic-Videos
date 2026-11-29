"""Geometry helpers: poses, projection, back-projection, Sim(3) alignment, voxel grids.

Conventions used everywhere in this project
-------------------------------------------
* Poses are camera-to-world 4x4 matrices (T_c2w).
* Camera frame: x right, y down, z forward (OpenCV / TUM convention).
* "scan frame" = the coordinate frame of the Bonn laser-scanned ground-truth model.
* Units are metres once a cloud is in the scan frame.
"""
import numpy as np

# ---------------------------------------------------------------------------
# Bonn RGB-D Dynamic constants (from the dataset web page, "Evaluation" section)
# ---------------------------------------------------------------------------
T_ROS = np.array([[-1, 0, 0, 0],
                  [0, 0, 1, 0],
                  [0, 1, 0, 0],
                  [0, 0, 0, 1]], dtype=np.float64)

T_M = np.array([[1.0157, 0.1828, -0.2389, 0.0113],
                [0.0009, -0.8431, -0.6413, -0.0098],
                [-0.3009, 0.6147, -0.8085, 0.0111],
                [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)

BONN_K = np.array([[542.822841, 0.0, 315.593520],
                   [0.0, 542.576870, 237.756098],
                   [0.0, 0.0, 1.0]], dtype=np.float64)
BONN_HW = (480, 640)

# How to turn a pose from groundtruth.txt into a camera->scan-frame pose.
# 'bonn_official' follows the dataset page: T_g = T_ROS * T_0 * T_ROS * T_m
# (T_ROS is its own inverse). The others exist only so check_alignment.py can
# prove which one is right on real data.
CONVENTIONS = {
    "bonn_official": lambda T: T_ROS @ T @ T_ROS @ T_M,
    "raw": lambda T: T,
    "raw_Tm": lambda T: T @ T_M,
    "ros_only": lambda T: T_ROS @ T @ T_ROS,
}


# ---------------------------------------------------------------------------
# Rotations / TUM format
# ---------------------------------------------------------------------------
def quat_to_rot(q):
    """q: (..., 4) as (qx, qy, qz, qw) -> (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return R.reshape(q.shape[:-1] + (3, 3))


def rot_to_quat(R):
    """R: (3, 3) -> (qx, qy, qz, qw)."""
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def tum_to_mats(arr):
    """(N, 7) [tx ty tz qx qy qz qw] -> (N, 4, 4)."""
    arr = np.atleast_2d(np.asarray(arr, dtype=np.float64))
    T = np.tile(np.eye(4), (len(arr), 1, 1))
    T[:, :3, :3] = quat_to_rot(arr[:, 3:7])
    T[:, :3, 3] = arr[:, :3]
    return T


def mats_to_tum(T):
    T = np.asarray(T)
    out = np.zeros((len(T), 7))
    for i, Ti in enumerate(T):
        out[i, :3] = Ti[:3, 3]
        out[i, 3:] = rot_to_quat(Ti[:3, :3])
    return out


# ---------------------------------------------------------------------------
# Points and cameras
# ---------------------------------------------------------------------------
def transform(T, P):
    """Apply a 4x4 (rigid, similarity or general affine) transform to (N, 3) points."""
    T = np.asarray(T)
    return P @ T[:3, :3].T + T[:3, 3]


def backproject(depth, K, stride=1, min_depth=0.1, max_depth=6.0):
    """Depth image (H, W) in metres -> camera-frame points (N, 3) and pixel coords (v, u)."""
    H, W = depth.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    d = depth[v, u]
    ok = (d > min_depth) & (d < max_depth) & np.isfinite(d)
    u, v, d = u[ok].astype(np.float64), v[ok].astype(np.float64), d[ok].astype(np.float64)
    x = (u - K[0, 2]) / K[0, 0] * d
    y = (v - K[1, 2]) / K[1, 1] * d
    return np.stack([x, y, d], axis=1), (v.astype(np.int64), u.astype(np.int64))


def backproject_pixels(depth_vals, u, v, K):
    x = (u - K[0, 2]) / K[0, 0] * depth_vals
    y = (v - K[1, 2]) / K[1, 1] * depth_vals
    return np.stack([x, y, depth_vals], axis=1)


def project(P_world, T_c2w, K, H, W, min_z=0.05):
    """Project world points into an image.

    Returns integer pixel coords (u, v), depth z along the camera axis and a
    validity mask (in front of the camera and inside the image).
    """
    Pc = transform(np.linalg.inv(T_c2w), P_world)
    z = Pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uf = K[0, 0] * Pc[:, 0] / z + K[0, 2]
        vf = K[1, 1] * Pc[:, 1] / z + K[1, 2]
    valid = (z > min_z) & np.isfinite(uf) & np.isfinite(vf)
    u = np.zeros(len(z), dtype=np.int64)
    v = np.zeros(len(z), dtype=np.int64)
    u[valid] = np.round(uf[valid]).astype(np.int64)
    v[valid] = np.round(vf[valid]).astype(np.int64)
    valid &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, z, valid


# ---------------------------------------------------------------------------
# Sim(3) / Umeyama
# ---------------------------------------------------------------------------
def umeyama(src, dst, with_scale=True):
    """Find s, R, t minimising ||dst - (s R src + t)||^2. src, dst: (N, 3)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    X, Y = src - mu_s, dst - mu_d
    cov = Y.T @ X / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (X ** 2).sum() / n
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def sim3_matrix(s, R, t):
    T = np.eye(4)
    T[:3, :3] = s * np.asarray(R)
    T[:3, 3] = t
    return T


def apply_sim3_to_poses(s, R, t, T_c2w):
    """Move camera-to-world poses into another frame; the rotation stays orthonormal
    and only the camera centre gets scaled."""
    T_c2w = np.asarray(T_c2w)
    out = T_c2w.copy()
    out[..., :3, :3] = R @ T_c2w[..., :3, :3]
    out[..., :3, 3] = (s * (R @ T_c2w[..., :3, 3].T)).T + t
    return out


def ate_rmse(pred_centres, gt_centres):
    return float(np.sqrt(((pred_centres - gt_centres) ** 2).sum(1).mean()))


# ---------------------------------------------------------------------------
# Voxels
# ---------------------------------------------------------------------------
def voxel_keys(P, size):
    return np.floor(P / size).astype(np.int64)


def voxel_downsample(P, size):
    """Centroid of the points in each occupied voxel."""
    if len(P) == 0:
        return P.reshape(0, 3)
    k = voxel_keys(P, size)
    k = k - k.min(0)
    dims = k.max(0) + 1
    lin = (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
    _, inv, counts = np.unique(lin, return_inverse=True, return_counts=True)
    out = np.zeros((len(counts), 3))
    for d in range(3):
        out[:, d] = np.bincount(inv, weights=P[:, d], minlength=len(counts))
    return out / counts[:, None]
