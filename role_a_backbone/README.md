# Occlusion-Aware Static 3D Reconstruction from Dynamic Videos

EECS 542 — University of Michigan

## Project Overview

The objective of this project is to reconstruct static 3D environments from dynamic videos while removing moving objects and recovering background geometry that may be temporarily occluded.

We use pretrained MonST3R as the reconstruction backbone and aim to improve static reconstruction through temporal reliability and visibility-aware voxel fusion.

## Pipeline

```text
Input RGB Video
       |
       v
MonST3R Backbone
       |
       v
Shared Reconstruction Cache
       |
       v
Occlusion-Aware Voxel Fusion
       |
       v
Static 3D Reconstruction
       |
       v
Ground-Truth Evaluation
```

## Repository Structure

```text
├── scripts/
│   ├── run_bonn.sh
│   ├── evaluate_bonn.py
│   └── prepare_cache.py
├── environment/
├── patches/
├── results/
│   └── bonn/
├── docs/
│   ├── CACHE_FORMAT.md
│   ├── GEOMETRY.md
│   └── GREAT_LAKES_SETUP.md
└── README.md
```

## MonST3R Backbone Implementation

- Pretrained MonST3R backbone setup.
- Automated Bonn inference and evaluation pipeline.
- Camera trajectory and depth evaluation.
- Sim(3) trajectory alignment.
- Standardized reconstruction cache generation.
- Geometry and point cloud sanity checks.

All backbone experiments are performed without model retraining.

## Bonn Dataset Results

We have processed 10 Bonn sequences with 110 frames per sequence, resulting in a total of 1,100 frames.

| Sequence | ATE (m) ↓ | Abs Rel ↓ | Delta 1 (%) ↑ |
|---|---:|---:|---:|
| balloon | 0.04274 | 0.04520 | 97.65 |
| balloon2 | 0.05947 | 0.04846 | 98.09 |
| crowd | 0.00924 | 0.02305 | 99.63 |
| crowd2 | 0.02392 | 0.09401 | 93.21 |
| moving_obstructing_box | 0.01369 | 0.04063 | 98.48 |
| placing_obstructing_box | 0.01186 | 0.03731 | 99.17 |
| removing_obstructing_box | 0.01183 | 0.03207 | 99.27 |
| person_tracking | 0.03670 | 0.03113 | 99.36 |
| synchronous | 0.00164 | 0.05880 | 97.18 |
| static | 0.03755 | 0.03786 | 99.32 |

### Backbone Comparison

| Evaluation | Abs Rel ↓ | Delta 1 (%) ↑ |
|---|---:|---:|
| Original MonST3R paper | 0.06300 | 96.40 |
| Our 3 overlapping sequences | 0.06674 | 96.20 |
| Our 10 sequences | 0.04469 | 98.15 |

Depth metrics use per-sequence scale-and-shift alignment and valid-pixel-weighted aggregation.

Only three of the five official Bonn evaluation sequences overlap with our selected sequences. Therefore, these results serve as a backbone sanity check rather than an exact reproduction.

Detailed results are available in:

- [Backbone metrics](results/bonn/backbone_metrics.csv)
- [Paper comparison](results/bonn/paper_comparison.json)
- [Individual sequence results](results/bonn/sequences/)

## Shared Reconstruction Cache

The generated caches are stored on Great Lakes:

```text
/scratch/eecs542f26s001_class_root/eecs542f26s001_class/cspinje/EECS542_Project/cache/bonn/
```

Each sequence contains:

- RGB images and predicted depth maps.
- Initial and cleaned confidence maps.
- Original and enlarged dynamic masks.
- Camera poses and intrinsics.
- Frame identifiers and Sim(3) transformation.
- Cache metadata.

Team members can use these caches without rerunning MonST3R. Filesystem access must be configured before accessing the shared directory.

## Documentation

| Document | Description |
|---|---|
| [Cache Format](docs/CACHE_FORMAT.md) | Cache structure and Python loading example |
| [Geometry](docs/GEOMETRY.md) | Backprojection, alignment and visibility conventions |
| [Great Lakes Setup](docs/GREAT_LAKES_SETUP.md) | Installation and experiment execution |

For downstream reconstruction development, start with the Cache Format and Geometry documents.
## Agreed Bonn Frame Windows - November 29, 2026

All nine agreed Bonn sequences are now available, with 110 frames
per sequence (990 frames total).

### Reconstruction caches

Four existing sequences were reused:
- balloon
- balloon2
- crowd2
- synchronous

Five sequences were reconstructed using the corrected frame windows:
- crowd
- moving_obstructing_box
- person_tracking
- placing_obstructing_box
- removing_obstructing_box

The unified Great Lakes cache root is:

/scratch/eecs542f26s001_class_root/eecs542f26s001_class/cspinje/EECS542_Project/cache/bonn_agreed

This directory contains symbolic links to the appropriate original
and corrected caches without duplicating the underlying data.

The separate trajectory-based scan-frame Sim(3) root is:

/scratch/eecs542f26s001_class_root/eecs542f26s001_class/cspinje/EECS542_Project/bonn_scan_sim3

Use the external Sim(3) root explicitly rather than the original
cache-internal transformations.

### Results

| Sequence | Frames | Trajectory ATE RMSE (cm) |
|---|---:|---:|
| balloon | 110 | 4.50 |
| balloon2 | 110 | 6.29 |
| crowd | 110 | 1.28 |
| crowd2 | 110 | 2.43 |
| moving_obstructing_box | 110 | 8.69 |
| person_tracking | 110 | 7.55 |
| placing_obstructing_box | 110 | 5.70 |
| removing_obstructing_box | 110 | 6.19 |
| synchronous | 110 | 0.17 |

Detailed metrics: `results/bonn/agreed_window_metrics.csv`

Trajectory transformations: `results/bonn_scan_sim3/`

The five successful reruns required 5520 seconds in total,
averaging 10.04 seconds per frame on an RTX PRO 6000 Blackwell.
This includes reconstruction, global optimization and output
generation, rather than network inference alone.

### Reproducibility

- `scripts/windows_rerun.txt`: corrected frame-window configuration.
- `scripts/run_bonn_windows.sh`: Slurm reconstruction script.
- `scripts/convert_bonn_windows.sh`: cache conversion and Sim(3) fitting.
- `scripts/prepare_cache.py`: updated cache preparation.
- `patches/monst3r_agreed_windows.patch`: MonST3R source modifications.

The conversion pipeline depends on the Role C evaluation toolkit
and its per-sequence coordinate-frame fixes.

The MonST3R patch disables image cropping, changes the demo flow-loss
threshold from 25 to 20, and adds a non-finite flow-loss safeguard
for the non-batched optimizer.

The initial placing_obstructing_box run failed due to non-finite
optimization values. The recovery run completed successfully with
the safeguard, which skipped 6 non-finite flow-loss evaluations.

### Validation and limitations

- All nine caches contain 110 frames.
- All five corrected caches passed frame and timestamp validation.
- All nine trajectory Sim(3) transformations passed numerical checks.
- Trajectory ATE does not establish dense reconstruction accuracy.
- ICP-refined alignment and scale diagnostics are separate from ATE.
- Corrected-window depth evaluation and TUM experiments remain pending.
- Original backbone evaluation results are retained separately.
- The corrected demo runtime is not directly comparable with the
  original evaluation pipeline runtime.

## Additional Diagnostic: Optical-Flow Loss Ablation (November 30, 2026)

To investigate the depth-scale inconsistency in `placing_obstructing_box`, MonST3R was rerun with `flow_loss_weight=0.0`, using the same 110 input frames and reconstruction settings.

Both reconstructions were evaluated using Prem's `fusion.tools.check_scale` utility, Bonn camera intrinsics, identical original dynamic masks, and a sampling interval of two frames.

| Metric | Original | No-flow |
|---|---:|---:|
| Runtime (s) | 1018 | 421 |
| Runtime per frame (s) | 9.25 | 3.83 |
| Trajectory ATE (cm) | 5.70 | 6.32 |
| Trajectory Sim(3) scale | 2.2805 | 2.2725 |
| Overall depth scale | 8.2531 | 8.0774 |
| Minimum per-frame depth scale | 5.260 | 5.232 |
| Median per-frame depth scale | 8.382 | 8.208 |
| Maximum per-frame depth scale | 12.986 | 15.826 |
| Depth-scale spread (%) | 92.17 | 129.07 |
| Depth-to-trajectory scale ratio | 2.091 | 2.823 |
| Native dynamic pixels (%) | 16.16 | 0.00 |

Depth-scale spread is defined as `(maximum - minimum) / median × 100%`.

### Findings

- Disabling optical-flow loss reduced reconstruction runtime by 58.6%.
- The reconstruction completed without the previous flow-related NaN failure.
- Temporal depth-scale inconsistency persisted and became more severe.
- The NaN safeguard is therefore unlikely to be the sole cause of the original depth-scale failure.

### Limitations

Setting `flow_loss_weight=0.0` also disables native motion-mask generation. Original dynamic masks were reused only during evaluation through a temporary symbolic-link cache. Consequently, this experiment is not a pure flow-loss-only ablation.

The no-flow ICP alignment was not evaluated because the ground-truth scan NPZ was unavailable locally. Final dense reconstruction accuracy was therefore not compared.

The published `bonn_agreed` caches remain unchanged. The `placing_obstructing_box` sequence remains classified as a backbone failure case and is reported separately from the main evaluation averages.

### Diagnostic Results

- `results/bonn/no_flow_diagnostic/original_scale.txt`
- `results/bonn/no_flow_diagnostic/no_flow_scale.txt`

### Great Lakes Experimental Outputs

Relative to the project scratch directory:

- Raw reconstruction: `results/bonn/no_flow_experiment/placing_obstructing_box/`
- Converted cache: `cache/bonn_no_flow/placing_obstructing_box/`

These experimental outputs are separate from the published reconstruction caches.
