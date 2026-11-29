# fusion/: shared voxel fusion + visibility rule (Role B)

numpy + scipy + pillow only, CPU only. About 40 ms per frame for 110 Bonn frames on a laptop.

## Run on Role A's MonST3R cache (Great Lakes)

Role A's cache stores depth and poses in MonST3R's own scale. The `sim3.json` inside the cache maps to
the trajectory frame, **not** the laser-scan frame that the GT uses. The scan-frame fits are in Role A's
shared `bonn_scan_sim3` directory, so always pass `--sim3-root` pointing there. A sequence with no file
there fails loudly instead of falling back to the cache's `sim3.json`.

```bash
export P=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/cspinje/EECS542_Project
export BONN_CACHE=$P/cache/bonn
export BONN_RAW=$P/datasets/bonn/rgbd_bonn_dataset
export SIM3=<shared bonn_scan_sim3 dir>        # find it with: find $P -maxdepth 3 -name bonn_scan_sim3
python -m fusion.fuse --cache-root $BONN_CACHE --seqs balloon --config fusion/configs/ours.json \
    --sim3-root $SIM3 --results-root ~/results
```
`--sim3-root` accepts `<seq>/sim3.json` and `<seq>.json`, with `<seq>` either `balloon` or `rgbd_bonn_balloon`.
**If a sequence scores badly with those files** (balloon did: 44 cm accuracy), the usual cause is the fit.
It fits camera centres only, and when the camera moves along nearly one line, the rotation about that line is
left unconstrained. `fusion/tools/fit_sim3_pose.py` fits the Sim(3) to matching pixels of the cache depth and Bonn's sensor depth instead (no camera motion needed),
and with `--icp` it refines the result against the scan. It prints how far the static depth points are from the
scan under each Sim(3):
```bash
python -m fusion.tools.fit_sim3_pose --cache $BONN_CACHE/balloon --seq $BONN_RAW/rgbd_bonn_balloon \
    --fix role_c_eval/fixes/rgbd_bonn_balloon.json --gt ~/gt/rgbd_bonn_balloon.npz \
    --compare $SIM3/balloon/sim3.json --icp --out ~/sim3_pose/balloon/sim3.json
```
To fit a sequence with Role C's centres-only fit, write the file into a folder you own (the cache is read-only):
`python role_c_eval/fit_sim3.py --cache $BONN_CACHE/balloon --seq $BONN_RAW/rgbd_bonn_balloon --fix role_c_eval/fixes/rgbd_bonn_balloon.json --out ~/sim3_scan/balloon/sim3.json`.
Folder names `balloon/` and `rgbd_bonn_balloon/` both work, and outputs always go to
`results/<method>/rgbd_bonn_<seq>/` so they match Role C's `gt/` files.
Check `config.json` in each output: it records which `sim3` file and scale were used.

Input choice (`fusion` section of the config; every method shares it):
`conf_name` = `conf` | `conf_cleaned` (−inf = removed by MonST3R's cleaning, treated as no depth),
`mask_name` = `dynmask` | `dynmask_enlarged`,
`intrinsics` = none (the cache's `intrinsics.npy`, MonST3R's estimate) | `"bonn"` (Bonn's calibration, rescaled to the
cache resolution). MonST3R overestimates the focal length by 17–28% when the camera barely moves (crowd2, synchronous).
The fit tools take the same option, as `--intrinsics bonn`.

## Run

```bash
# ours, on every sequence in a cache root  ->  results/ours/<seq>/
python -m fusion.fuse --cache-root cache/bonn --config fusion/configs/ours.json --results-root results

# one sequence, a baseline rule, or parameter overrides
python -m fusion.fuse --cache cache/bonn/rgbd_bonn_balloon --rule native_masking --results-root results
python -m fusion.fuse --cache-root cache/bonn --config fusion/configs/ours.json \
    --method abl_no_seen_through --set use_seen_through=false

# then Role C's scorer, and a quick table
python evaluate.py --results-root results --gt-dir gt          # in role_c_share/
python -m fusion.tools.summarize --results-root results --gt-dir <role_c>/gt
```

Each run writes `results/<method>/<seq>/`:

| file | contents |
|---|---|
| `static.ply` | voxels in the final map (centroid of the points in each voxel), scan frame, metres |
| `accept_log.npz` | one row per candidate voxel: `xyz`, `accept_frame` (-1 = never), `first_seen_frame`, `final_state` (1 = in map), `voxel_size`, plus `voxel_key`, `n_points` and the rule's counters (`score`, `n_vis`, `n_seen`, `n_occ`, ...) |
| `runtime.json` | `{"s_per_frame": ...}`, fusion time only (disk I/O excluded) |
| `config.json` | every parameter used, voxel counts, share of each visibility case |

Frame numbers are positions in the cache's `frame_ids.txt`. `accept_frame` is the most recent
frame the voxel entered the map, so a voxel that was removed and re-admitted gets the later frame.

## What fuse() does per frame

1. Back-project pixels with `depth > 0` and `conf >= conf_min` (static-masked pixels only,
   unless `dyn_candidates=true`) through `A = Sim3 @ T_c2w` into the scan frame. Quantise them to
   2 cm voxels; voxels not seen before become candidates.
2. Project every candidate's centroid into the frame in one vectorised call. Compare its depth z with
   D(u), using δ = max(delta_min, α·z) in metres:
   - visible: |z − D| < vis_band·δ
   - occluded: D < z − δ
   - seen-through: D > z + δ, and the 3×3 minimum depth around u is also > z + δ (edge guard)
   - unobserved: otherwise
3. The rule turns these four cases into the set of voxels in the map at frame t.

`A` may contain scale. MonST3R's Sim(3) has scale, and the fake cache's poses carry Bonn's T_m,
which scales by about 1.06. So the code inverts A in full rather than using Rᵀ, and converts tolerances
from metres to camera depth units.

## Writing a baseline (Thirulok)

```python
from fusion.rules import Rule, register, VISIBLE, OCCLUDED, SEEN_THROUGH
import numpy as np

@register
class TemporalVoting(Rule):
    name = "temporal_voting"
    def __init__(self, k=5):
        super().__init__(k=k); self.k = k; self.votes = np.zeros(0, np.int32)
    def grow(self, n):                      # called every frame with the new voxel count
        self.votes = self._grow(self.votes, n, 0)
    def update(self, obs):                  # -> bool (n,): in the map now
        self.votes += obs.hits_static > 0
        return self.votes >= self.k
```

`obs` gives each voxel's values for frame t:
- `case`: one of the four cases above
- `weight`: normalised confidence
- `dyn`: whether the pixel it projects to is dynamic-masked
- `hits_static` / `hits_dyn`: how many pixels' 3D points landed in it this frame
- `is_new`
- `frame`: the raw images and pose, if a rule needs them

Offline rules, such as mask aggregation over the whole video, can return their decision from
`finalize(obs_last)`. Their `accept_frame` is then the last frame. To run a rule that lives in another
file, import that file before calling `fuse(cache_dir, TemporalVoting(k=5), {}, out_dir)`.

## Parameters

`configs/ours.json` holds the current config. **It is provisional:** it was tuned on the fake cache's
balloon sequence only, and must be re-tuned on MonST3R balloon + moving_obstructing_box, then frozen.

| fusion | default | | rule (`ours`) | default |
|---|---|---|---|---|
| voxel_size | 0.02 | | theta / theta_low | 3 / 1 |
| alpha, delta_min | 0.03, 0.04 | | k_min | 3 |
| vis_band | 0.5 in ours.json | | rho | 0.2 |
| edge_guard | 1 (3×3) | | lam (seen-through) | 1 |
| conf_ref | per-sequence median conf | | lam_occ (occluded) | 0 |
| dyn_candidates | false | | w_dyn | 0 |
| max_depth | none | | score clamp | [-5, 10] |
| causal | true | | use_dynmask / use_conf / use_seen_through | true |

The score is clamped to [-5, 10], as in log-odds occupancy mapping. Without the clamp, a surface that
was visible for 60 frames would need 60 seen-through frames before it could be removed.

Ablation switches from the work split:
- no seen-through penalty: `use_seen_through=false`
- occluded treated as negative evidence: `lam_occ=1`
- no confidence weighting: `use_conf=false`
- no dynamic mask: `use_dynmask=false dyn_candidates=true`
- offline instead of causal: `causal=false`
- θ / α sweeps: use `fusion.sweep`

## Tuning sweep

Two stages, on balloon + moving_obstructing_box only:
`configs/grid_stage1_inputs.json` (inputs, α, visible band), then `configs/grid_stage2_rule.json`
(θ, k_min, ρ, λ) with the stage-1 winner copied into `base`. Add `--sim3-root` as for `fuse`.

```bash
python -m fusion.sweep --cache cache/bonn/rgbd_bonn_balloon --gt gt/rgbd_bonn_balloon.npz \
    --eval-code <role_c_share> --grid fusion/configs/grid_default.json --out sweeps/balloon.csv
```
On Great Lakes, use `slurm/sweep.sbatch`, which runs a CPU job array that splits the grid.

## Robustness test before MonST3R outputs exist

The fake cache's masks are oracle masks, so native masking is close to perfect on it.
`python -m fusion.tools.degrade_masks` makes a copy of a cache in which each mask is either dropped
(probability 0.3) or eroded by 5 px.
