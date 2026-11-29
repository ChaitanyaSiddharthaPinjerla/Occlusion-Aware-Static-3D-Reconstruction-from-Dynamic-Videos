#!/bin/bash
# CPU-only job array: one task per Bonn sequence -> gt/<seq>.npz
# Submit from the role_c_eval folder:   sbatch slurm/prepare_gt.sbatch
# No GPU needed, so this does not use the class's 15-GPU limit.
#SBATCH --job-name=roleC_gt
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-9
#SBATCH --output=logs/gt_%A_%a.out

SEQS=(rgbd_bonn_balloon rgbd_bonn_balloon2 rgbd_bonn_crowd rgbd_bonn_crowd2
      rgbd_bonn_moving_obstructing_box rgbd_bonn_placing_obstructing_box
      rgbd_bonn_removing_obstructing_box rgbd_bonn_person_tracking
      rgbd_bonn_synchronous rgbd_bonn_static)
SEQ=${SEQS[$SLURM_ARRAY_TASK_ID]}
DATA=${DATA:-data}          # folder with the unzipped sequences + gt_scan_1cm.npy
CACHE=${CACHE:-cache/bonn}  # Role A's MonST3R cache (for frame_ids.txt)

mkdir -p logs gt
source env/bin/activate 2>/dev/null || true

if [ -f "$CACHE/$SEQ/frame_ids.txt" ]; then
  FRAMES="--frame-ids $CACHE/$SEQ/frame_ids.txt"
else
  FRAMES="--start 30 --num 110"   # placeholder until Role A's cache exists; must match it
fi

python prepare_sequence_gt.py --seq "$DATA/$SEQ" --gt "$DATA/gt_scan_1cm.npy" \
    $FRAMES --out "gt/$SEQ.npz" --debug-ply
