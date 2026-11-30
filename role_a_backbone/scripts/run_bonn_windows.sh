#!/bin/bash

#SBATCH --job-name=bonn_windows
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=gpu-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-4%1
#SBATCH --output=logs/bonn_windows_%A_%a.out

set -euo pipefail

module load python3.11-anaconda/2024.02
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate monst3r_blackwell

export MPLBACKEND=Agg
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

PROJECT_HOME="$HOME/EECS542_Project"
PROJECT_SCRATCH="/scratch/eecs542f26s001_class_root/eecs542f26s001_class/cspinje/EECS542_Project"

SEQUENCES=(
    moving_obstructing_box
    crowd
    person_tracking
    placing_obstructing_box
    removing_obstructing_box
)

SEQUENCE="${SEQUENCES[$SLURM_ARRAY_TASK_ID]}"

INPUT="$PROJECT_SCRATCH/monst3r_input/rgbd_bonn_$SEQUENCE"
OUTPUT="$PROJECT_SCRATCH/results/bonn/agreed_windows"

mkdir -p "$OUTPUT"

cd "$PROJECT_HOME/monst3r"

echo "Sequence: $SEQUENCE"
echo "Input: $INPUT"
echo "Output: $OUTPUT/$SEQUENCE"

nvidia-smi

START=$(date +%s)

PYTHON_EXEC="$HOME/.conda/envs/monst3r_blackwell/bin/python"

echo "Python executable: $PYTHON_EXEC"

"$PYTHON_EXEC" -c "import sys, torch, gradio; print(sys.executable); print(torch.__version__); print(gradio.__version__); print('CUDA available:', torch.cuda.is_available())"

"$PYTHON_EXEC" -u demo.py \
    --input_dir "$INPUT" \
    --output_dir "$OUTPUT" \
    --seq_name "$SEQUENCE" \
    --weights checkpoints/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt.pth \
    --image_size 512 \
    --num_frames 110 \
    --batch_size 4 \
    --not_batchify

END=$(date +%s)

echo "Runtime: $((END - START)) seconds"

echo "$((END - START))" > "$OUTPUT/$SEQUENCE/runtime_seconds.txt"

echo "Completed: $SEQUENCE"
