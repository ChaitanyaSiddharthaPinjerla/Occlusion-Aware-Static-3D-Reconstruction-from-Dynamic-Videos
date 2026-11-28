#!/bin/bash
# CPU-only parameter sweep, split across a job array (no GPU needed for fusion).
#   sbatch --array=0-7 fusion/slurm/sweep.sbatch <cache_dir> <gt.npz> <role_c_dir> <grid.json> <out.csv>
# Each task runs every 8th config of the grid and writes <out>_<idx>.csv; concatenate afterwards.
#SBATCH --job-name=fusion-sweep
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
module load python
source env/bin/activate 2>/dev/null || true
N=${SLURM_ARRAY_TASK_COUNT:-1}
python -m fusion.sweep --cache "$1" --gt "$2" --eval-code "$3" --grid "$4" --out "$5" \
    --workers "$SLURM_CPUS_PER_TASK" --array-index "${SLURM_ARRAY_TASK_ID:-0}" --array-size "$N"
