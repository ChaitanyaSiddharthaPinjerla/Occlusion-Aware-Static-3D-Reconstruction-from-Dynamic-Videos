#!/bin/bash
# Role D: CPU sweeps / ablations / baseline runs as a job array (fusion is CPU only).
#   sbatch --array=0-7 slurm_d/sweep.sbatch <spec.json> <cache_root> <out_root> <csv_prefix> [extra args...]
# e.g.
#   sbatch --array=0-1 slurm_d/sweep.sbatch baselines/configs/sweeps.json $BONN $P/results_sweep $P/sweeps/tune \
#          --only native_masking temporal_voting mask_aggregation --seqs balloon moving_obstructing_box --light
# Every run uses Prem's evaluation alignment (alignment/sim3_bonnK) and Role C's evaluator from the repo.
# Each task writes <csv_prefix>_<idx>.csv; tune.py / make_figures.py read the glob.
#SBATCH --job-name=roleD-sweep
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
P=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/thirulok/proj
set +u; source $P/activate.sh; set -u
cd $P/repo
SPEC=$1; CROOT=$2; OUT=$3; CSV=$4; shift 4
python -m baselines.sweep --spec "$SPEC" --cache-root "$CROOT" --out-root "$OUT" \
    --csv "${CSV}_${SLURM_ARRAY_TASK_ID:-0}.csv" --eval-code $P/repo/role_c_eval --gt-dir $P/gt \
    --sim3-root $P/repo/alignment/sim3_bonnK \
    --workers "${SLURM_CPUS_PER_TASK:-4}" --skip-existing \
    --array-index "${SLURM_ARRAY_TASK_ID:-0}" --array-size "${SLURM_ARRAY_TASK_COUNT:-1}" "$@"
