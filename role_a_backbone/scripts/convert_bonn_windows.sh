#!/bin/bash

set -euo pipefail

PROJECT_HOME="$HOME/EECS542_Project"
PROJECT_SCRATCH="/scratch/eecs542f26s001_class_root/eecs542f26s001_class/cspinje/EECS542_Project"

PYTHON_EXEC="$HOME/.conda/envs/monst3r_blackwell/bin/python"

BONN_DATA="$PROJECT_SCRATCH/datasets/bonn/rgbd_bonn_dataset"
WINDOW_INPUT="$PROJECT_SCRATCH/monst3r_input"
RAW_ROOT="$PROJECT_SCRATCH/results/bonn/agreed_windows"
CACHE_ROOT="$PROJECT_SCRATCH/cache/bonn_corrected"

SCAN_SIM3="$PROJECT_HOME/results/bonn_scan_sim3"
SHARED_SIM3="$PROJECT_SCRATCH/bonn_scan_sim3"

SEQUENCE="${1:?Usage: convert_bonn_windows.sh SEQUENCE}"

case "$SEQUENCE" in
    moving_obstructing_box|crowd|person_tracking|placing_obstructing_box|removing_obstructing_box)
        ;;
    *)
        echo "Invalid sequence: $SEQUENCE"
        exit 1
        ;;
esac

RAW="$RAW_ROOT/$SEQUENCE"
INPUT="$WINDOW_INPUT/rgbd_bonn_$SEQUENCE"
CACHE="$CACHE_ROOT/$SEQUENCE"
DATA="$BONN_DATA/rgbd_bonn_$SEQUENCE"
FIX="$PROJECT_HOME/role_c_eval/fixes/rgbd_bonn_$SEQUENCE.json"

cd "$PROJECT_HOME"

echo "========================================"
echo "Processing: $SEQUENCE"
echo "========================================"

# Check required inputs
test -d "$RAW"
test -d "$INPUT"
test -d "$DATA"
test -f "$FIX"
test -f "$INPUT/frame_ids.txt"

mkdir -p "$CACHE_ROOT"
mkdir -p "$SCAN_SIM3/$SEQUENCE"

# Step 1: Convert raw predictions
"$PYTHON_EXEC" scripts/prepare_cache.py \
    --dataset bonn \
    --sequence "$SEQUENCE" \
    --input-dir "$RAW" \
    --rgb-dir "$INPUT" \
    --frame-ids "$INPUT/frame_ids.txt" \
    --output-dir "$CACHE"

# Step 2: Compute scan-frame alignment
"$PYTHON_EXEC" role_c_eval/fit_sim3.py \
    --cache "$CACHE" \
    --seq "$DATA" \
    --fix "$FIX" \
    --out "$SCAN_SIM3/$SEQUENCE/sim3.json"

# Step 3: Verify timestamp correspondence
cmp "$INPUT/frame_ids.txt" "$CACHE/frame_ids.txt"

# Step 4: Verify number of frames
test "$(wc -l < "$CACHE/frame_ids.txt")" -eq 110

echo "Cache files:"
find "$CACHE" -type f | wc -l

echo "Scan-frame alignment:"
cat "$SCAN_SIM3/$SEQUENCE/sim3.json"

echo "========================================"
echo "Conversion completed: $SEQUENCE"
echo "Cache: $CACHE"
echo "Awaiting validation before publication"
echo "========================================"
