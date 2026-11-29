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