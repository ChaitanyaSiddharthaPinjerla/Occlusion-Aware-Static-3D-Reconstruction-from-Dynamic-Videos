#!/bin/bash
#SBATCH --job-name=monst3r_bonn
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=gpu-rtx6000
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-8%1
#SBATCH --output=/home/cspinje/EECS542_Project/logs/%x_%A_%a.out
#SBATCH --error=/home/cspinje/EECS542_Project/logs/%x_%A_%a.err

set -eo pipefail

# Project paths
PROJECT_HOME=/home/cspinje/EECS542_Project

export PROJECT_SCRATCH=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/cspinje/EECS542_Project

PYTHON_EXEC=/home/cspinje/.conda/envs/monst3r_blackwell/bin/python

# Remaining Bonn sequences
SEQUENCES=(
    balloon
    crowd
    crowd2
    moving_obstructing_box
    placing_obstructing_box
    removing_obstructing_box
    person_tracking
    synchronous
    static
)

SEQUENCE="${SEQUENCES[$SLURM_ARRAY_TASK_ID]}"

# Input and output paths
DATASET_DIR="$PROJECT_SCRATCH/datasets/bonn/rgbd_bonn_dataset/rgbd_bonn_${SEQUENCE}"

RESULTS_DIR="$PROJECT_SCRATCH/results/bonn/automated"

OUTPUT_DIR="$RESULTS_DIR/$SEQUENCE"

CACHE_DIR="$PROJECT_SCRATCH/cache/bonn/$SEQUENCE"

# Activate environment
module load python3.11-anaconda/2024.02

source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate monst3r_blackwell

export PATH="/home/cspinje/.conda/envs/monst3r_blackwell/bin:$PATH"
export MPLBACKEND=Agg
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

mkdir -p "$RESULTS_DIR"

echo "========================================"
echo "Sequence: $SEQUENCE"
echo "Job ID: $SLURM_JOB_ID"
echo "Array task: $SLURM_ARRAY_TASK_ID"
echo "Compute node: $(hostname)"
echo "Start time: $(date)"
echo "Output: $OUTPUT_DIR"
echo "Cache: $CACHE_DIR"
echo "========================================"

nvidia-smi

# Verify GPU
"$PYTHON_EXEC" -c "
import torch
assert torch.cuda.is_available()
print('PyTorch:', torch.__version__)
print('GPU:', torch.cuda.get_device_name(0))
"

# Check whether all raw predictions exist
raw_complete() {

    test -s "$OUTPUT_DIR/pred_traj.txt" || return 1
    test -s "$OUTPUT_DIR/pred_intrinsics.txt" || return 1

    for ((i=0; i<110; i++)); do

        printf -v idx "%04d" "$i"

        test -s "$OUTPUT_DIR/frame_${idx}.png" || return 1
        test -s "$OUTPUT_DIR/frame_${idx}.npy" || return 1
        test -s "$OUTPUT_DIR/conf_${i}.npy" || return 1
        test -s "$OUTPUT_DIR/init_conf_${i}.npy" || return 1
        test -s "$OUTPUT_DIR/dynamic_mask_${i}.png" || return 1
        test -s "$OUTPUT_DIR/enlarged_dynamic_mask_${i}.png" || return 1

    done

    return 0
}

# Skip already completed sequences
if [ -f "$OUTPUT_DIR/pipeline_complete.txt" ] && \
   [ -f "$CACHE_DIR/metadata.json" ]; then

    echo "Sequence already completed. Skipping."
    exit 0

fi

# ==========================================
# STAGE 1: MonST3R inference
# ==========================================

if raw_complete; then

    echo "Raw predictions already exist."
    echo "Skipping MonST3R inference."

else

    echo "Starting MonST3R inference..."
    INFERENCE_START=$(date +%s)

    # Preserve any incomplete previous results
    if [ -d "$OUTPUT_DIR" ]; then
        mv "$OUTPUT_DIR" "${OUTPUT_DIR}.incomplete_${SLURM_JOB_ID}"
    fi

    cd "$PROJECT_HOME/monst3r"

    INFERENCE_STATUS=0

    "$PYTHON_EXEC" -u -m torch.distributed.run \
        --standalone \
        --nproc_per_node=1 \
        launch.py \
        --mode=eval_pose \
        --pretrained="checkpoints/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt.pth" \
        --eval_dataset=bonn \
        --seq_list "$SEQUENCE" \
        --pose_eval_stride=1 \
        --n_iter=300 \
        --no_crop \
        --output_dir="$RESULTS_DIR" \
        || INFERENCE_STATUS=$?

    # Verify outputs even if native evaluation failed
    if ! raw_complete; then
        echo "ERROR: Raw predictions are incomplete."
        exit 1
    fi

    if [ "$INFERENCE_STATUS" -ne 0 ]; then
        echo "WARNING: MonST3R returned a nonzero exit code."
        echo "Raw predictions exist; continuing evaluation."
    fi

    INFERENCE_END=$(date +%s)

    INFERENCE_TIME=$((INFERENCE_END - INFERENCE_START))

    echo "$INFERENCE_TIME" > "$OUTPUT_DIR/inference_runtime_seconds.txt"

    echo "MonST3R runtime: $INFERENCE_TIME seconds"

fi

# ==========================================
# STAGE 2: Depth evaluation
# ==========================================

cd "$PROJECT_HOME"

echo "Starting depth evaluation..."

"$PYTHON_EXEC" -u scripts/evaluate_bonn.py \
    --sequence "$SEQUENCE" \
    --input-dir "$OUTPUT_DIR" \
    --stage depth

# ==========================================
# STAGE 3: Camera pose evaluation
# ==========================================

echo "Starting camera pose evaluation..."

"$PYTHON_EXEC" -u scripts/evaluate_bonn.py \
    --sequence "$SEQUENCE" \
    --input-dir "$OUTPUT_DIR" \
    --stage pose

# ==========================================
# STAGE 4: Sim(3) alignment
# ==========================================

echo "Starting Sim(3) alignment..."

"$PYTHON_EXEC" -u scripts/evaluate_bonn.py \
    --sequence "$SEQUENCE" \
    --input-dir "$OUTPUT_DIR" \
    --stage sim3

# ==========================================
# STAGE 5: Standardized cache
# ==========================================

echo "Preparing standardized cache..."

if [ -d "$CACHE_DIR" ]; then

    echo "Existing cache found. Preserving previous copy."

    mv "$CACHE_DIR" "${CACHE_DIR}.backup_${SLURM_JOB_ID}"

fi

"$PYTHON_EXEC" -u scripts/prepare_cache.py \
    --dataset bonn \
    --sequence "$SEQUENCE" \
    --input-dir "$OUTPUT_DIR" \
    --rgb-dir "$DATASET_DIR/rgb_110" \
    --output-dir "$CACHE_DIR"

# ==========================================
# STAGE 6: Completion verification
# ==========================================

test -s "$OUTPUT_DIR/pose_metrics.json"
test -s "$OUTPUT_DIR/depth_metrics.json"
test -s "$OUTPUT_DIR/sim3.json"
test -s "$CACHE_DIR/metadata.json"

echo "Completed at $(date)" > "$OUTPUT_DIR/pipeline_complete.txt"

echo "========================================"
echo "SUCCESS: $SEQUENCE"
echo "End time: $(date)"
echo "========================================"