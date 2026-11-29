# Role D: baselines, ablations, figures

Everything here runs on the shared fusion module (`fusion/`, Role B). A baseline is only an
admission rule, so every method uses the same voxel grid, back-projection, Sim(3), tolerances and
candidate voxels as ours. CPU only (numpy, scipy, pillow, pandas, matplotlib), no Open3D or GL needed.

```
baselines/rules.py          the three rules (registered in fusion.rules.RULES)
baselines/mask_agg.py       mask aggregation, 2D stage (in memory, no cache copy on disk)
baselines/run.py            run baselines -> results/<method>/<seq>/  (+ metrics.json with --eval-code)
baselines/sweep.py          parameter grids / named runs, scored, one CSV row per (run, sequence)
baselines/tune.py           pick each baseline's setting on the tuning sequences -> frozen config
baselines/configs/baselines.json   provisional settings;  baselines_frozen.json  written by tune.py
baselines/configs/sweeps.json      tuning + trade-off grids (incl. ours' theta and alpha)
ablations/ablations.json    the ablation runs of ours
figures/make_figures.py     every figure + the ablation / sweep LaTeX tables
slurm_d/sweep.sbatch        CPU job array wrapper (account eecs542f26s001_class)
```

## The baselines

| method | rule (per voxel) | knobs (frozen value chosen by `tune.py`) |
|---|---|---|
| `native_masking` | in the map once ≥ `min_hits` static-masked pixels with confidence ≥ `conf_rel`·median land in it; never removed | `conf_rel`, `min_hits` |
| `temporal_voting` | in the map while static-masked pixels have landed in it in ≥ `k` frames (and in ≥ `min_ratio` of the frames it was in view); causal | `k`, `min_ratio` |
| `mask_aggregation` | DAS3R-style, offline. (a) 2D: mask of frame t = union of masks of frames t±`mask_w`, dilated by `mask_r` px. (b) 3D: over the whole video, a voxel hit by dynamic-masked pixels in ≥ `dyn_frac` of its hit frames is dynamic for the whole video and is removed together with a `dilate`-voxel margin. Decided after the last frame. | `mask_w`, `mask_r`, `dyn_frac`, `dilate` |

`conf_rel` is relative to the per-sequence median confidence, because MonST3R confidence is
unnormalised. Ours normalises its confidence the same way. The fake cache's confidence is 0/1, so
`conf_rel` only matters on real MonST3R caches.

`mask_aggregation` is offline, so its `accept_frame` is the last frame of the window for every
accepted voxel. Its recovery delay is therefore "end of window − first visible" by construction.

## Run

```bash
source /scratch/eecs542f26s001_class_root/eecs542f26s001_class/thirulok/proj/activate.sh   # sets $P, PYTHONPATH
cd $P/repo

# 1. tune (tuning sequences only, same as ours), CPU job array, light = keep only metrics.json
sbatch --array=0-7 slurm_d/sweep.sbatch baselines/configs/sweeps.json $P/cache/bonn $P/results_sweep $P/sweeps/real \
       --seqs balloon moving_obstructing_box --light
python -m baselines.tune --csv "$P/sweeps/real_*.csv" --tune-seqs balloon moving_obstructing_box \
       --base-config baselines/configs/baselines.json --out baselines/configs/baselines_frozen.json

# 2. final baseline runs, all 9 sequences -> results/<method>/<seq>/  (Role C scores these)
python -m baselines.run --config baselines/configs/baselines_frozen.json --cache-root $P/cache/bonn \
       --results-root $P/results --eval-code $P/role_c --gt-dir $P/gt

# 3. ablations of ours, all 9 sequences -> results/abl_*/<seq>/
sbatch --array=0-5 slurm_d/sweep.sbatch ablations/ablations.json $P/cache/bonn $P/results $P/sweeps/abl

# 4. trade-off sweeps on all 9 sequences (theta for ours, k for voting, ...)
sbatch --array=0-15 slurm_d/sweep.sbatch baselines/configs/sweeps.json $P/cache/bonn $P/results_sweep $P/sweeps/all --light

# 5. figures + tables
python -m figures.make_figures all --results-root $P/results --cache-root $P/cache/bonn --gt-dir $P/gt \
       --csv "$P/sweeps/all_*.csv" --frozen baselines/configs/baselines_frozen.json --out $P/figures
```

## Ablations (`ablations/ablations.json`, all are `--set` overrides of `fusion/configs/ours.json`)

| name | override | question it answers |
|---|---|---|
| `abl_no_seen_through` | `use_seen_through=false` | does seen-through (free-space) evidence remove contamination? |
| `abl_occ_negative` | `lam_occ=1` | voting-like: occlusion counts against a voxel. Does that lose revealed walls? (reviewer) |
| `abl_no_conf` | `use_conf=false` | is confidence weighting needed? |
| `abl_no_dynmask` | `use_dynmask=false dyn_candidates=true` | geometry evidence only, no dynamic mask |
| `abl_offline` | `causal=false` | decide after all frames instead of frame by frame |
| θ, α sweeps | `ours_theta`, `ours_alpha` in `sweeps.json` | sensitivity, and the trade-off curve |

## Figures (`figures/make_figures.py`)

| figure | file |
|---|---|
| side-by-side static maps, coloured by distance to the scan (red = contamination > 5 cm) | `maps_<seq>.png/pdf` |
| time strip of the revealed region R from the camera (grey hidden / orange uncovered / green in map) | `timestrip_<seq>`, `revealed_curve_<seq>` |
| recovery-delay histogram | `delay_hist[_<seq>]` |
| contamination (and revealed recall) vs completion ratio as θ / k / conf / dyn_frac change | `tradeoff` |
| ablation table, sweep tables (best k, ...) | `ablation_table.tex`, `sweep_tables.tex` |

## Scratch file-count limit

The class `/scratch` fileset has a hard limit of 1,048,576 files shared by the whole class, and it
was full on 2026-11-28. So: no venv (use the `python3.11-anaconda/2024.02` module), mask
aggregation is done in memory, and sweeps use `--light`.
