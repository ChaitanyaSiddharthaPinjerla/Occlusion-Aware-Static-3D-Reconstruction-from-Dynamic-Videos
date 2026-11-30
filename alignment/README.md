# alignment/: evaluation Sim(3), MonST3R cache → laser-scan frame

`sim3_bonnK/<seq>/sim3.json` gives `p_scan = scale · R · p_cache + t`. Use it with `--sim3-root alignment/sim3_bonnK` and
fusion setting `intrinsics: "bonn"`, which `fusion/configs/ours.json` already sets. **Every method uses these same files.**
They are for evaluating geometry only. **Don't use them for ATE:** their camera-path error is 20–80 cm by design, so ATE
keeps coming from Role A's trajectory fit in `bonn_scan_sim3`.

## How they were made

```bash
python -m fusion.tools.fit_sim3_pose --cache <cache>/<seq> --seq <bonn raw>/rgbd_bonn_<seq> --intrinsics bonn \
    --fix role_c_eval/fixes/rgbd_bonn_<seq>.json --gt gt/rgbd_bonn_<seq>.npz --icp --out alignment/sim3_bonnK/<seq>/sim3.json
```

1. **Intrinsics:** Bonn's calibrated intrinsics replace MonST3R's estimate. MonST3R overestimates the focal length by
   17–28% on near-static sequences.
2. **Starting fit:** trimmed Umeyama on 3D pairs from the same static pixel in cache depth and Bonn sensor depth. This
   needs no camera motion. Fitting on camera centres fails here, because MonST3R's translation scale is off by anywhere from
   −17% to more than 10× on these short paths.
3. **Refinement:** trimmed ICP of static cache depth points onto the GT scan points.

The sensor depth and the scan are used only for this evaluation alignment, never by a method.

**Alignment gate:** ICP must move the starting fit by less than 4° and change its scale by less than 10%, and the median
distance from static depth points to the scan must be under 5 cm. The columns "within 5 cm" and "per-frame scale spread"
describe cache quality (MonST3R's depth consistency), not the alignment, so they are reported, not gated. An earlier
60%-within-5 cm gate was dropped because it rejected sequences whose alignment was right but whose depth scale drifts
between frames.

## Per-sequence check (all with Bonn intrinsics)

| sequence | ICP move | ICP median | within 5 cm | per-frame depth scale (spread) | corr(scale, dyn-mask) | MonST3R fx / Bonn | group |
|---|---|---|---|---|---|---|---|
| balloon | 1.95°, ×0.987 | 2.2 cm | 77.3% | 9.43–9.81 (4%) | +0.17 | 1.025 | main |
| balloon2 | 1.56°, ×0.980 | 2.6 cm | 71.9% | 9.02–9.43 (4%) | +0.49 | 1.022 | main |
| crowd2 | 2.57°, ×1.009 | 3.4 cm | 60.0% | 8.59–9.31 (8%) | −0.51 | 1.174 | main |
| synchronous | 0.90°, ×0.966 | 2.5 cm | 73.2% | 8.50–8.87 (4%) | −0.71 | 1.275 | main |
| moving_obstructing_box | 0.97°, ×0.975 | 3.1 cm | 56.6% | 6.33–8.75 (31%) | +0.14 | 1.036 | main |
| removing_obstructing_box | 1.40°, ×0.973 | 2.5 cm | 61.5% | 6.68–7.83 (15%) | +0.03 | 1.088 | main |
| crowd | 1.98°, ×0.967 | **5.2 cm** | 49.1% | 7.83–8.81 (12%) | +0.55 | 1.228 | alignment-limited |
| person_tracking | **7.23°, ×0.789** | **5.9 cm** | 46.4% | 7.29–8.21 (12%) | +0.75 | 1.085 | alignment-limited |
| placing_obstructing_box | 2.84°, ×1.007 | **93.1 cm** | 28.9% | 5.26–12.99 (92%) | −0.10 | 1.040 | alignment-limited (cache) |

Spread = (max − min) / median of the per-frame depth scale, from `fusion/tools/check_scale.py --per-frame --every 2`.

**Alignment-limited:** crowd and person_tracking fail the gate with both full and rigid ICP. Their depth scale moves with
how much of the frame people cover, so MonST3R's depth itself is inconsistent there. They are reported in a separate
group using the full-ICP fits stored here. Comparisons between methods remain fair, since every method shares the
alignment, but their absolute numbers are less reliable. This grouping was decided before any method was scored on them.

**placing_obstructing_box:** ICP converges (it moves the fit by only 2.8°), but the median distance is still 93 cm. The
cache's depth scale is about 5.3 for frames 0–38, then climbs to 13.0 by frame 70 as the scene comes closer (sensor
median depth 3.0 → 1.7 m), and settles at 8.3–8.8. No single Sim(3) can cover a 92% scale jump. This is the sequence that
hit a NaN during MonST3R's global optimisation. Its numbers mostly measure this cache failure, not fusion.

**Depth-scale drift (moving_obstructing_box, removing_obstructing_box):** the per-frame scale follows scene distance. On
box it is 6.3–7.2 when the scene is about 1 m away (frames 0–16) and about 8.6 at frames 18–38, then steady within 1% at
2.4–3 m (frames 40+). Its correlation with the dynamic mask is low (+0.14), so the box isn't causing it.
