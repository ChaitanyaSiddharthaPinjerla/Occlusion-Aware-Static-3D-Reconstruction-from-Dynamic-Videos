# Geometry and Coordinate Conventions

This document describes the transformations required to reconstruct 3D points from the shared MonST3R cache.

## 1. Coordinate Systems

```text
Image pixels and depth
        |
        v
Camera coordinates
        |
        v
MonST3R world coordinates
        |
        v
Bonn trajectory coordinates
        |
        v
Laser-scan coordinates (pending verification)
```

The cached camera poses and depth maps are stored in MonST3R's native coordinate system.

## 2. Backprojection

For a pixel (u, v) with predicted Z-depth d:

$$
p_c = dK^{-1}
\begin{bmatrix}
u\\v\\1
\end{bmatrix}
$$

where K is the intrinsic matrix of the corresponding frame.

```python
pixel = np.array([u, v, 1.0])
p_camera = depth[v, u] * np.linalg.solve(K, pixel)
```

Depth represents camera-space Z-depth, not Euclidean distance.

## 3. Camera-to-World Transformation

The cached camera pose contains rotation R and translation t.

$$
p_w = Rp_c+t
$$

```python
R = T_c2w[:3, :3]
t = T_c2w[:3, 3]

p_world = R @ p_camera + t
```

The inverse transformation is:

$$
p_c = R^T(p_w-t)
$$

## 4. Sim(3) Alignment

The similarity transformation aligns the predicted camera trajectory to the Bonn ground-truth trajectory.

$$
p_b = sR_sp_w+t_s
$$

```python
s = sim3["scale"]
R_s = np.asarray(sim3["R"])
t_s = np.asarray(sim3["t"])

p_bonn = s * (R_s @ p_world) + t_s
```

The inverse transformation is:

$$
p_w = \frac{1}{s}R_s^T(p_b-t_s)
$$

The aligned points have an estimated metric scale.

The transformation to laser-scan coordinates remains to be verified.

## 5. Reconstructing a Complete Frame

```python
valid = (
    np.isfinite(depth) &
    (depth > 0) &
    np.isfinite(conf) &
    (dynmask == 0)
)

v, u = np.nonzero(valid)

pixels = np.stack(
    [u, v, np.ones_like(u)],
    axis=1
)

# Camera coordinates
points_camera = (
    pixels @ np.linalg.inv(K).T
) * depth[v, u, None]

# MonST3R world coordinates
points_world = points_camera @ R.T + t

# Bonn trajectory coordinates
points_bonn = s * (points_world @ R_s.T) + t_s

colors = rgb[v, u]
```

This produces static-mask-filtered 3D observations before voxel fusion.

## 6. Projection and Visibility

To project a world point into another camera frame:

$$
p_c=R^T(p_w-t)
$$

$$
u=f_x\frac{X_c}{Z_c}+c_x
$$

$$
v=f_y\frac{Y_c}{Z_c}+c_y
$$

Compare the projected depth with the observed depth:

$$
r=z_{pred}-z_{obs}
$$

| Condition | Interpretation |
|---|---|
| abs(r) <= epsilon | Geometrically consistent |
| r > epsilon | Potentially occluded |
| r < -epsilon | Potential free-space conflict |

Points outside the image, behind the camera or without reliable observed depth have unknown visibility.

These are candidate visibility rules. Final thresholds and temporal reasoning will be determined by the team.

Projected and observed depths must use the same units.

## 7. Voxelization

For a voxel size h and grid origin o:

$$
k=\left\lfloor\frac{p-o}{h}\right\rfloor
$$

```python
voxel_size = 0.02  # Example: 2 cm
grid_origin = np.zeros(3)

voxel_keys = np.floor(
    (points_bonn - grid_origin) / voxel_size
).astype(np.int64)
```

Voxel sizes are metric only after appropriate scale alignment.

Use consistent voxel sizes and grid origins across methods.

## 8. Geometry Verification

A round-trip projection test was performed on Balloon2.

| Metric | Result |
|---|---:|
| Pixel reprojection error | 3.80e-10 pixels |
| Depth reconstruction error | 3.75e-13 |

Three diagnostic point clouds were also generated using all 110 frames and a pixel sampling stride of four.

| Point cloud | Observations |
|---|---:|
| All points | 1,351,680 |
| Static-mask-filtered | 1,274,275 |
| Static mask and finite cleaned confidence | 176,987 |

These checks verify numerical consistency and demonstrate differences in retained observations. They do not establish reconstruction accuracy or unique surface loss.

## 9. Important Notes

- Apply Sim(3) only once.
- Use the cached intrinsics with the cached image resolution.
- Do not apply depth evaluation scale and shift to reconstructed geometry.
- Do not treat predicted dynamic masks as ground truth.
- Occlusion does not necessarily indicate incorrect geometry.
- Laser-scan alignment and final fusion parameters remain pending.