# Shared Reconstruction Cache

The pretrained MonST3R backbone has been executed on 10 Bonn sequences, each containing 110 frames. The generated caches allow team members to implement and evaluate reconstruction methods without rerunning MonST3R.

## Cache Location

```text
/scratch/eecs542f26s001_class_root/eecs542f26s001_class/cspinje/EECS542_Project/cache/bonn/
```

The actual caches are stored on Great Lakes. GitHub contains the implementation, metadata and evaluation results.

## Available Sequences

- balloon
- balloon2
- crowd
- crowd2
- moving_obstructing_box
- placing_obstructing_box
- removing_obstructing_box
- person_tracking
- synchronous
- static

Total: 10 sequences and 1,100 frames.

## Cache Structure

Each sequence contains the following files:

```text
balloon2/
├── rgb_0000.png
├── depth_0000.npy
├── conf_0000.npy
├── conf_cleaned_0000.npy
├── dynmask_0000.png
├── dynmask_enlarged_0000.png
├── ...
├── poses.txt
├── intrinsics.npy
├── frame_ids.txt
├── sim3.json
└── metadata.json
```

Frame indices range from 0000 to 0109.

## File Description

| File | Shape | Description |
|---|---|---|
| rgb_XXXX.png | (384, 512, 3) | Processed RGB image |
| depth_XXXX.npy | (384, 512) | Predicted Z-depth |
| conf_XXXX.npy | (384, 512) | Initial confidence |
| conf_cleaned_XXXX.npy | (384, 512) | Confidence after native cleaning |
| dynmask_XXXX.png | (384, 512) | Predicted dynamic mask |
| dynmask_enlarged_XXXX.png | (384, 512) | Enlarged dynamic mask |
| poses.txt | (110, 16) | Flattened camera-to-world matrices |
| intrinsics.npy | (110, 3, 3) | Camera intrinsic matrices |
| frame_ids.txt | 110 lines | Original RGB filenames |
| sim3.json | — | Scale, rotation and translation |
| metadata.json | — | Cache conventions and statistics |

## Loading the Cache

```python
import json
import numpy as np
from pathlib import Path
from PIL import Image

cache_dir = Path("/path/to/cache/bonn/balloon2")

with open(cache_dir / "metadata.json") as f:
    metadata = json.load(f)

N = metadata["num_frames"]

poses = np.loadtxt(
    cache_dir / "poses.txt"
).reshape(N, 4, 4)

intrinsics = np.load(cache_dir / "intrinsics.npy")

with open(cache_dir / "sim3.json") as f:
    sim3 = json.load(f)

frame_ids = (
    cache_dir / "frame_ids.txt"
).read_text().splitlines()

# Load one frame
i = 0

rgb = np.asarray(
    Image.open(cache_dir / f"rgb_{i:04d}.png")
)

depth = np.load(cache_dir / f"depth_{i:04d}.npy")
conf = np.load(cache_dir / f"conf_{i:04d}.npy")

conf_cleaned = np.load(
    cache_dir / f"conf_cleaned_{i:04d}.npy"
)

dynmask = np.asarray(
    Image.open(cache_dir / f"dynmask_{i:04d}.png")
)

K = intrinsics[i]
T_c2w = poses[i]

# Observation masks
valid_depth = np.isfinite(depth) & (depth > 0)
valid_cleaned = np.isfinite(conf_cleaned)

static_mask = dynmask == 0
dynamic_mask = dynmask == 255
```

## Important Conventions

- RGB images, depth maps, confidence maps and masks share the same resolution.
- Depth is stored in MonST3R's native scale, not meters.
- Camera poses are camera-to-world transformations.
- Confidence values are not probabilities.
- Cleaned confidence may contain negative infinity.
- Dynamic masks use 0 for static and 255 for dynamic pixels.
- Dynamic masks are predictions, not ground truth.
- Sim(3) has not already been applied to the cached predictions.

See [GEOMETRY.md](GEOMETRY.md) for coordinate transformations.

## Team Usage

Use initial confidence for developing the proposed reconstruction method and cleaned confidence for baseline or diagnostic comparisons.

Keep the original caches unchanged and save reconstruction outputs in separate directories.

The caches can be loaded using NumPy and Pillow without requiring MonST3R or a GPU.

## Limitations

- Extremely small positive depth values may require additional filtering.
- The original Bonn evaluation uses index-based frame association.
- Alignment to the laser-scanned reference remains to be verified.
- Great Lakes cache access must be configured for team members.
- TUM caches are pending.