#!/bin/bash
# CPU-only parameter sweep, split across a job array (no GPU needed for fusion).
#   mkdir -p logs
#   sbatch --array=0-3 fusion/slurm/sweep.sbatch <cache_dir> <gt.npz> <role_c_eval dir> <grid.json> <out.csv> [sim3_root]
# Each task runs every Nth config of the grid and writes <out>_<idx>.csv; concatenate afterwards.
# Run from the repo root. Keep venvs/outputs in $HOME, not the class /scratch (file-count limit).
#SBATCH --job-name=fusion-sweep
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
module load python
source "${VENV:-$HOME/env542}/bin/activate"
N=${SLURM_ARRAY_TASK_COUNT:-1}
EXTRA=()
[ -n "${6:-}" ] && EXTRA=(--sim3-root "$6")
python -m fusion.sweep --cache "$1" --gt "$2" --eval-code "$3" --grid "$4" --out "$5" "${EXTRA[@]}" \
    --workers "$SLURM_CPUS_PER_TASK" --array-index "${SLURM_ARRAY_TASK_ID:-0}" --array-size "$N"
