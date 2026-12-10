# Occlusion-Aware Static 3D Reconstruction from Dynamic Videos

**EECS 542 | University of Michigan | Fall 2026**

Chaitanya Pinjerla · Prem Sundar Balamuthiah · Thirulok Sundar Mohan Rasu · Yamini Sri Krubha

📄 **[Read the final report (PDF)](report/final_report.pdf)**

## Overview

We reconstruct a static 3D map from dynamic RGB videos using pretrained [MonST3R](https://github.com/Junyi42/monst3r), without additional model training. Native dynamic masking can leave moving-object artifacts, while temporal voting can delay or reject temporarily occluded static surfaces.

Our contribution is a **visibility-aware voxel fusion rule** that distinguishes hidden surfaces from absent surfaces, together with a controlled evaluation protocol for newly revealed geometry.

## Methodology

```mermaid
flowchart LR
    A[RGB video] --> B[MonST3R]
    B --> C[Depth, poses, confidence, masks]
    C --> D[2 cm voxel grid]
    D --> E[Visibility-aware fusion]
    E --> F[Static 3D map]
    F --> G[Evaluation]
```

Candidate voxels are projected into each frame and compared against predicted depth using calibrated camera intrinsics.

| State | Evidence |
| --- | --- |
| Visible on a static pixel | Positive confidence-weighted support |
| Occluded | Neutral: being hidden is not evidence of absence |
| Seen-through | Negative: a later ray reaches a surface behind the candidate |
| Unobserved or ambiguous | Neutral |

A voxel enters the map when its accumulated score reaches 2, it has at least two static visible observations, and its seen-through ratio is below 0.35. It is removed when the score falls below 1. The fusion decisions are causal given cached backbone predictions.

## Experimental setup and results

We evaluate nine Bonn RGB-D Dynamic sequences, each containing 110 timestamp-associated frames (990 frames total), using an NVIDIA RTX PRO 6000 Blackwell GPU for backbone reconstruction. All methods share the MonST3R predictions, calibrated Bonn intrinsics, 2 cm voxel grid and evaluation alignment. Laser scans and sensor depth are used for ground truth and alignment, not as inputs to MonST3R or the visibility rule.

Parameters are tuned only on `balloon` and `moving_obstructing_box`, then frozen. The table below reproduces the final report's Main 6 results (Table 5).

| Method | Accuracy ↓ (cm) | Completion ↑ (%) | Cont. 5 cm ↓ (%) | Cont. 10 cm ↓ (%) | Revealed recall ↑ (%) | Delay ↓ (frames) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native masking | 14.1 | 93.0 | 38.1 | 22.0 | **94.4** | **4.3** |
| Temporal voting | 8.9 | 90.6 | 25.5 | 11.6 | 91.7 | 14.5 |
| Mask aggregation | 12.0 | **93.5** | 40.8 | 22.8 | **94.4** | 71.3 |
| **Ours** | **4.4** | 88.7 | **20.8** | **6.8** | 89.3 | 9.0 |

Accuracy is mean point-to-scan distance; completion and revealed recall use a 5 cm threshold. Contamination is the percentage of map points beyond the specified distance from the scan. Delay is the mean of per-sequence median recovery delays.

- **Against temporal voting:** approximately 51% lower reconstruction error, 41% lower 10 cm contamination, and 38% lower recovery delay, with a modest reduction in completion and recall.
- **Matched completion:** similar 5 cm contamination at approximately 86–87% completion, but lower error (3.9 vs. 6.4 cm) and delay (11.5 vs. 21.2 frames).
- **Four untuned sequences:** 4.1 cm accuracy error and 6.8% contamination at 10 cm.
- **Ablations:** penalizing occlusion reduces revealed recall from 89.3% to approximately 73% and increases delay from 9 to 30 frames. Removing seen-through evidence increases 5 cm contamination from 20.8% to 27.3%.
- **Backbone:** mean trajectory ATE RMSE of 4.76 cm across all nine sequences. The five corrected-window GPU reruns average 10.04 s/frame; the report's CPU fusion benchmark averages 161 ms/frame over the Main 6, excluding I/O. These are separate measurements.

![Observed and revealed geometry in the removing-box sequence](report/figures/revealed_removing.png)

*Grey: never observed; blue: observed; orange: newly revealed.*

## Repository branches

The project is organized by team contribution. Final code and results remain on their respective branches; the older fusion configuration on `main` is provisional.

| Branch | Contents |
| --- | --- |
| [main](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/tree/main) | Shared MonST3R source, evaluation toolkit, consolidated report tables and this README |
| [chaitu-role-a](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/tree/chaitu-role-a) | Backbone setup, inference, shared cache format, trajectory metrics and failure diagnostics |
| [prem](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/tree/prem) | Initial fusion implementation and development configuration |
| [prem-monst3r](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/tree/prem-monst3r) | Final visibility-aware fusion, frozen parameters, depth-based alignment and scale diagnostics |
| [thirulok](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/tree/thirulok) | Frozen baselines, ablations, parameter sweeps, result CSVs and figures; includes the final fusion implementation |
| [yamini-role-c](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/tree/yamini-role-c) | Ground-truth generation, frame windows, scan refinement, cache conversion and evaluation metrics |

## Reproducing the report

1. **Backbone and cache:** follow the [backbone setup](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/blob/chaitu-role-a/role_a_backbone/docs/GREAT_LAKES_SETUP.md), [backbone README](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/blob/chaitu-role-a/role_a_backbone/README.md) and [cache format](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/blob/chaitu-role-a/role_a_backbone/docs/CACHE_FORMAT.md). Use the agreed [frame windows](role_c_eval/windows.txt).
2. **Ground truth:** follow the [evaluation toolkit](role_c_eval/README.md). Use each cache's exact `frame_ids.txt`, its per-sequence transform in `role_c_eval/fixes/`, and the final report's revealed-set thresholds `--dyn-dist 0.25 --min-hidden 5` (not the older development defaults).
3. **Fusion and baselines:** use the `thirulok` branch, which includes the frozen fusion and baseline configurations and the final scan alignment.

With prepared Bonn prediction caches and ground-truth NPZs, run the following from a Linux/Bash environment:

```bash
git clone --branch thirulok https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos.git
cd Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos
python -m pip install -r role_c_eval/requirements.txt

# Replace with your local paths to the prepared data.
CACHE=/path/to/bonn_agreed
GT=/path/to/gt

python -m fusion.fuse --cache-root "$CACHE" \
    --config fusion/configs/ours.json \
    --sim3-root alignment/sim3_bonnK --results-root results

python -m baselines.run --cache-root "$CACHE" \
    --config baselines/configs/baselines_frozen.json \
    --sim3-root alignment/sim3_bonnK --results-root results

# use the final evaluation toolkit from main
git checkout origin/main -- role_c_eval
python role_c_eval/evaluate.py --results-root results --gt-dir "$GT"
python role_c_eval/make_report_tables.py --results-root results --out tables
```

The [baseline README](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/blob/thirulok/baselines/README.md) documents the remaining ablation, tuning, sweep and figure-generation commands. The CPU fusion stage does not require a GPU. For dense evaluation, always use the final `alignment/sim3_bonnK` transforms rather than the trajectory-only Sim(3) fits used for ATE.

## Published results and report artifacts

The repository includes numerical summaries, independent evaluation records, LaTeX tables and figures supporting the final report. Each link below leads to the corresponding committed artifact.

| Report section / result | Published artifact |
| --- | --- |
| Sec. 3 — Method and frozen settings | [Fusion config](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/blob/prem-monst3r/fusion/configs/ours.json), [alignment details](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/blob/prem-monst3r/alignment/README.md) |
| Sec. 5, Tables 2–3 — Backbone ATE and no-flow diagnostic | [Agreed-window metrics CSV](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/blob/chaitu-role-a/role_a_backbone/results/bonn/agreed_window_metrics.csv), [diagnostic logs](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/tree/chaitu-role-a/role_a_backbone/results/bonn/no_flow_diagnostic) |
| Sec. 6, Tables 4–6 — Dataset, main results and separate sequences | [Report tables](report/tables/), [independent evaluation CSV (81 runs)](role_c_eval/tables/all_runs.csv) |
| Sec. 7, Table 7 — Ablations | [Ablation CSV](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/blob/thirulok/baselines/results_csv/ablation_table.csv), [LaTeX table](report/tables/ablations.tex) |
| Sec. 7 / Appendix A — Tuning and trade-offs | [Frozen baseline config](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/blob/thirulok/baselines/configs/baselines_frozen.json), [baseline and sweep CSVs](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/tree/thirulok/baselines/results_csv) |
| Figs. 3–6 — Qualitative and quantitative visualizations | [Static maps](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/blob/thirulok/report/figures/maps_balloon.pdf), [revealed surface recovery](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/blob/thirulok/report/figures/timestrip_removing_obstructing_box.pdf), [delay histogram](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/blob/thirulok/report/figures/delay_hist.pdf), [trade-off curves](https://github.com/ChaitanyaSiddharthaPinjerla/Occlusion-Aware-Static-3D-Reconstruction-from-Dynamic-Videos/blob/thirulok/report/figures/tradeoff.pdf) |

Each experiment produces a final `static.ply`, `accept_log.npz`, `config.json` and `runtime.json` under `results/<method>/<sequence>/`. Evaluation adds `metrics.json`. The committed CSVs and tables summarize these runs; The final report is in report/final_report.pdf. The raw Bonn dataset, checkpoints and large reconstruction caches are not included in this repository. They must be obtained or regenerated separately.

## Limitations

The Main 6 include balloon, balloon2, crowd2, synchronous, moving and removing obstructing box. Crowd and person tracking are alignment-limited; placing obstructing box has severe depth-scale inconsistency. All three are reported separately. The groups were defined before method scoring.

The no-flow diagnostic reduced runtime by 58.6% but worsened depth-scale spread; it also disabled native motion-mask generation, so it is not an isolated optical-flow-loss ablation. No-flow ICP was not evaluated. Short video windows, sparse seen-through observations and scan-assisted alignment also limit the conclusions.

## Team contributions

| Member | Responsibility |
| --- | --- |
| Chaitanya Pinjerla | MonST3R reconstruction, shared caches, trajectory evaluation and failure analysis |
| Prem Sundar Balamuthiah | Visibility-aware fusion, alignment, tuning and final runs |
| Thirulok Sundar Mohan Rasu | Baselines, ablations, sweeps and result visualizations |
| Yamini Sri Krubha | Ground truth, frame selection, cache conversion, evaluation and independent rescoring |

## Acknowledgments

Built on [MonST3R](https://github.com/Junyi42/monst3r) (ICLR 2025), the [Bonn RGB-D Dynamic dataset / ReFusion](https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/) (IROS 2019), and DAS3R-style masking. See the final project report for the full references. Third-party code, weights and data remain subject to their respective licenses and terms.
