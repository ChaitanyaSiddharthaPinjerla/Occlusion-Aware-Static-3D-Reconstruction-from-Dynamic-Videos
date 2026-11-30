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

## Run (what produced the reported numbers)

Every run uses Prem's frozen `fusion/configs/ours.json` (inputs, Bonn intrinsics, tolerances) and the shared
evaluation alignment `alignment/sim3_bonnK`. `slurm_d/sweep.sbatch` passes `--sim3-root` and Role C's evaluator.

```bash
source /scratch/eecs542f26s001_class_root/eecs542f26s001_class/thirulok/proj/activate.sh   # sets $P, PYTHONPATH
cd $P/repo
B=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/cspinje/EECS542_Project/cache/bonn_agreed
F=baselines/configs/baselines_frozen.json

# 1. tune on the tuning sequences only, same selection rule as ours (baselines/tune.py)
sbatch --array=0-1 slurm_d/sweep.sbatch baselines/configs/sweeps.json $B $P/results_sweep_real $P/sweeps_real/tune \
       --only native_masking temporal_voting mask_aggregation --seqs balloon moving_obstructing_box --light
python -m baselines.tune --csv "$P/sweeps_real/tune_*.csv" --tune-seqs balloon moving_obstructing_box \
       --base-config baselines/configs/baselines.json --out $F

# 2. frozen baselines on all 9 sequences -> $P/results/<method>/<seq>/ (+ metrics.json)
sbatch --array=0-1 slurm_d/sweep.sbatch baselines/configs/final.json $B $P/results $P/sweeps_real/final --config $F

# 3. ablations of ours on all 9 -> $P/results/abl_*/<seq>/
sbatch --array=0-1 slurm_d/sweep.sbatch ablations/ablations.json $B $P/results $P/sweeps_real/abl

# 4. trade-off curves (one knob per method, rest frozen) on all 9
sbatch --array=0-1 slurm_d/sweep.sbatch baselines/configs/tradeoff.json $B $P/results_sweep_real $P/sweeps_real/trade \
       --config $F --light

# 5. figures + tables (sequence groups as fixed by the team: main 6, 4 untuned, crowd/person_tracking, placing)
python -m figures.make_figures all --results-root $P/results --cache-root $B --gt-dir $P/gt \
       --sim3-root alignment/sim3_bonnK --csv "$P/sweeps_real/trade_*.csv" --frozen $F --out $P/figs_real
```

Copies of the sweep / final / ablation CSVs and the grouped tables are in `baselines/results_csv/`; the
report figures and tables are in `report/figures/`.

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
