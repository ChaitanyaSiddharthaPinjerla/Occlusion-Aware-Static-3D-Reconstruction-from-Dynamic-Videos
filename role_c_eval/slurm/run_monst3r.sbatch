#!/bin/bash
# FOR ROLE A: run MonST3R on every agreed Bonn window (one GPU job per sequence).
# Run from the monst3r/ folder of the team repo, after prepare_monst3r_input.py:
#   sbatch --array=0-8 /path/to/role_c_eval/slurm/run_monst3r.sbatch
# The A40s (48 GB) on spgpu are the safe choice for 110 frames at 512x384.
#SBATCH --job-name=monst3r_bonn
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/monst3r_%A_%a.out

WIN=${WIN:-../role_c_eval/windows.txt}          # "name start stride" per line
INPUT=${INPUT:-../role_c_eval/monst3r_input}    # from prepare_monst3r_input.py
OUT=${OUT:-demo_tmp}

mkdir -p logs
NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$WIN" | awk '{print $1}')
S=rgbd_bonn_${NAME#rgbd_bonn_}
echo "sequence $S"

# --not_batchify lowers memory (slower). If it still runs out of memory, replace it
# with: --window_wise --window_size 100 --window_overlap_ratio 0.5
python demo.py --input_dir "$INPUT/$S" --output_dir "$OUT" --seq_name "$S" \
    --num_frames 110 --not_batchify
