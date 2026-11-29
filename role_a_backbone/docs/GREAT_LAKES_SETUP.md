# Great Lakes Setup

This document describes how to reproduce the MonST3R backbone experiments and generate the shared reconstruction caches.

Team members using existing caches can skip the backbone installation and inference steps.

## 1. Project Structure

```text
~/EECS542_Project/
├── monst3r/
├── scripts/
├── environment/
├── patches/
├── docs/
├── results/
└── logs/
```

Large datasets, checkpoints, raw predictions and caches are stored in Great Lakes scratch storage.

```bash
export PROJECT_SCRATCH=/path/to/scratch/EECS542_Project
```

## 2. MonST3R Setup

Clone the official repository inside the project directory.

```bash
cd ~/EECS542_Project

git clone --recursive https://github.com/Junyi42/monst3r.git

cd monst3r

git checkout 574cc77ad278bad582f470e5382624e01f8769a7

git submodule update --init --recursive
```

Apply the compatibility patch:

```bash
git apply ../patches/evo_compatibility.patch
```

The patch resolves an incompatibility with evo 1.38.2.

## 3. Python Environment

```bash
module load python3.11-anaconda/2024.02

source "$(conda info --base)/etc/profile.d/conda.sh"

conda create -n monst3r_blackwell python=3.11 cmake=3.14.0 -y

conda activate monst3r_blackwell
```

Install PyTorch:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu128
```

Install MonST3R dependencies:

```bash
cd ~/EECS542_Project/monst3r

SAM2_BUILD_CUDA=0 python -m pip install \
    -r requirements.txt \
    -c ../environment/constraints_blackwell.txt
```

Install additional evaluation dependencies:

```bash
python -m pip install \
    imageio wandb tensorboard scikit-learn \
    scikit-image prettytable h5py evo==1.38.2 \
    -c ../environment/constraints_blackwell.txt

python -m pip check
```

The `environment/` directory contains snapshots of the working environments for reference.

## 4. Checkpoints and Dataset

Download the pretrained checkpoints using the instructions in the official [MonST3R repository](https://github.com/Junyi42/monst3r).

The main checkpoint should be accessible at:

```text
monst3r/checkpoints/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt.pth
```

The required optical flow and segmentation checkpoints should also be available at the locations expected by MonST3R.

Download the [Bonn RGB-D Dynamic dataset](https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_dataset.zip).

The dataset directory should follow this structure:

```text
$PROJECT_SCRATCH/datasets/bonn/
└── rgbd_bonn_dataset/
    └── rgbd_bonn_balloon2/
        ├── rgb/
        ├── depth/
        ├── groundtruth.txt
        ├── rgb_110/
        ├── depth_110/
        └── groundtruth_110.txt
```

Use MonST3R's official Bonn preprocessing script to generate the 110-frame subsets.

For a fresh checkout:

```bash
cd ~/EECS542_Project/monst3r

ln -s "$PROJECT_SCRATCH/datasets/bonn" data/bonn

cd datasets_preprocess

python prepare_bonn.py
```

## 5. Running the Backbone

The automated pipeline is available in:

```text
scripts/run_bonn.sh
```

Before submitting, update the project paths, Python executable, SLURM account and log locations to match your account.

The current script uses a high-memory GPU because the 110-frame inference exceeded the memory of a 48 GB GPU in our initial experiment.

```bash
cd ~/EECS542_Project

mkdir -p logs

sbatch scripts/run_bonn.sh
```

Monitor the jobs:

```bash
squeue -u "$USER"
```

The current job array processes nine sequences. Balloon2 was processed separately using the same backbone settings.

## 6. Automated Pipeline

The script performs the following stages:

1. MonST3R inference and global alignment.
2. Depth evaluation.
3. Camera pose evaluation.
4. Sim(3) alignment.
5. Shared cache generation.
6. Completion verification.

Existing complete predictions can be reused without rerunning inference.

## 7. Evaluation

Individual evaluation stages can be executed using:

```bash
python scripts/evaluate_bonn.py \
    --sequence balloon2 \
    --input-dir /path/to/predictions \
    --stage all
```

Available stages are `all`, `pose`, `depth` and `sim3`.

Depth evaluation requires a GPU in the current implementation.

The outputs include:

- `pose_metrics.json`
- `depth_metrics.json`
- `sim3.json`

Consolidated experimental results are available in `results/bonn/`.

## 8. Notes

- The current scripts use account-specific paths.
- Environment recreation has not been independently tested.
- SAM2's optional CUDA extension was disabled.
- Runtime includes backbone execution and native evaluation, not just neural network inference.
- Existing caches should be reused for downstream experiments whenever possible.

See [CACHE_FORMAT.md](CACHE_FORMAT.md) and [GEOMETRY.md](GEOMETRY.md) for reconstruction instructions.