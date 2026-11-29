import argparse
import sys
import os
import json
import numpy as np
import cv2
import torch

from pathlib import Path
from PIL import Image
from evo.core import geometry


# Project paths
PROJECT_HOME = Path.home() / "EECS542_Project"

sys.path.insert(
    0, str(PROJECT_HOME / "monst3r")
)

from dust3r.utils.vo_eval import load_traj, eval_metrics
from dust3r.depth_eval import depth_evaluation


# Save evaluation results
def save_json(path, data):

    with open(path, "w") as f:
        json.dump(data, f, indent=4, allow_nan=False)


# --------------------------------------------------
# 1. Camera pose evaluation
# --------------------------------------------------

def evaluate_pose(sequence, output_dir, gt_dir):

    print("\n===== CAMERA POSE EVALUATION =====")

    pred_data = np.loadtxt(
        output_dir / "pred_traj.txt"
    )

    gt_traj = load_traj(
        str(gt_dir / "groundtruth_110.txt"),
        traj_format="tum"
    )

    assert pred_data.shape == (110, 8)
    assert gt_traj[0].shape == (110, 7)

    assert np.isfinite(pred_data).all()
    assert np.isfinite(gt_traj[0]).all()

    # MonST3R quaternion order: WXYZ
    pred_traj = [
        pred_data[:, 1:],
        pred_data[:, 0]
    ]

    metric_file = output_dir / "pose_metrics.txt"

    ate, rpe_trans, rpe_rot = eval_metrics(
        pred_traj,
        gt_traj,
        seq=sequence,
        filename=str(metric_file)
    )

    results = {
        "ATE_m": float(ate),
        "RPE_translation_m": float(rpe_trans),
        "RPE_rotation_deg": float(rpe_rot)
    }

    assert all(
        np.isfinite(v) for v in results.values()
    )

    save_json(
        output_dir / "pose_metrics.json",
        results
    )

    print(json.dumps(results, indent=4))

    return results


# --------------------------------------------------
# 2. Depth evaluation
# --------------------------------------------------

def depth_read(filename):

    with Image.open(filename) as image:
        depth_png = np.asarray(image)

    assert np.max(depth_png) > 255

    # Convert Bonn depth to meters
    depth = depth_png.astype(np.float64) / 5000.0

    # Mark invalid ground-truth pixels
    depth[depth_png == 0] = -1.0

    return depth


def evaluate_depth(output_dir, gt_dir):

    print("\n===== DEPTH EVALUATION =====")

    pred_paths = sorted(
        output_dir.glob("frame_*.npy")
    )

    gt_paths = sorted(
        (gt_dir / "depth_110").glob("*.png")
    )

    assert len(pred_paths) == 110
    assert len(gt_paths) == 110

    # Load ground-truth depth maps
    gt_depth = np.stack(
        [depth_read(path) for path in gt_paths],
        axis=0
    )

    # Resize predicted depth to GT resolution
    pred_depth = np.stack(
        [
            cv2.resize(
                np.load(path),
                (gt_depth.shape[2], gt_depth.shape[1]),
                interpolation=cv2.INTER_CUBIC
            )
            for path in pred_paths
        ],
        axis=0
    )

    assert pred_depth.shape == gt_depth.shape
    assert np.isfinite(pred_depth).all()
    assert np.isfinite(gt_depth).all()

    valid_mask = (
        (gt_depth > 0) & (gt_depth < 70)
    )

    assert valid_mask.any()
    assert torch.cuda.is_available()

    print("Predicted depth shape:", pred_depth.shape)
    print("Ground-truth depth shape:", gt_depth.shape)
    print("Valid pixels:", valid_mask.sum())
    print("GPU:", torch.cuda.get_device_name(0))

    # Official MonST3R Bonn evaluation settings
    results, _, _, _ = depth_evaluation(
        pred_depth,
        gt_depth,
        max_depth=70,
        align_with_lad2=True,
        use_gpu=True
    )

    assert all(
        np.isfinite(v) for v in results.values()
    )

    # Convert numerical values for JSON serialization
    results = {
        key: float(value)
        for key, value in results.items()
    }

    results["valid_pixels"] = int(
        results["valid_pixels"]
    )

    save_json(
        output_dir / "depth_metrics.json",
        results
    )

    print(json.dumps(results, indent=4))

    return results


# --------------------------------------------------
# 3. Sim(3) alignment
# --------------------------------------------------

def export_sim3(output_dir, gt_dir, expected_ate):

    print("\n===== SIM(3) ALIGNMENT =====")

    pred_data = np.loadtxt(
        output_dir / "pred_traj.txt"
    )

    gt_data = np.loadtxt(
        gt_dir / "groundtruth_110.txt"
    )

    assert pred_data.shape == (110, 8)
    assert gt_data.shape == (110, 8)

    assert np.isfinite(pred_data).all()
    assert np.isfinite(gt_data).all()

    pred_positions = pred_data[:, 1:4]
    gt_positions = gt_data[:, 1:4]

    # Inspect camera motion
    pred_extent = np.linalg.norm(
        np.ptp(pred_positions, axis=0)
    )

    gt_extent = np.linalg.norm(
        np.ptp(gt_positions, axis=0)
    )

    print("Predicted trajectory extent:", pred_extent)
    print("GT trajectory extent (m):", gt_extent)

    # Calculate Umeyama alignment
    R, t, s = geometry.umeyama_alignment(
        pred_positions.T,
        gt_positions.T,
        with_scale=True
    )

    assert np.isfinite(R).all()
    assert np.isfinite(t).all()
    assert np.isfinite(s)
    assert s > 0

    assert np.allclose(
        R.T @ R,
        np.eye(3),
        atol=1e-6
    )

    assert np.isclose(
        np.linalg.det(R),
        1.0,
        atol=1e-6
    )

    # Apply transformation to predicted positions
    aligned_positions = (
        s * (R @ pred_positions.T).T + t
    )

    errors = np.linalg.norm(
        aligned_positions - gt_positions,
        axis=1
    )

    ate = np.sqrt(np.mean(errors ** 2))

    # Verify against pose evaluation
    assert np.isclose(
        ate,
        expected_ate,
        atol=1e-6
    ), "ATE does not match pose evaluation"

    sim3 = {
        "scale": float(s),
        "R": R.tolist(),
        "t": t.tolist(),

        "source_frame": "monst3r_world",
        "target_frame": "bonn_groundtruth_trajectory",

        "convention":
            "p_target = scale * R @ p_source + t",

        "association": "official_index_based",
        "num_frames": len(pred_positions),
        "ate_rmse_m": float(ate),

        "pred_trajectory_extent": float(pred_extent),
        "gt_trajectory_extent_m": float(gt_extent)
    }

    save_json(
        output_dir / "sim3.json",
        sim3
    )

    print("Scale:", s)
    print("Aligned ATE (m):", ate)
    print("ATE sanity check passed")

    return sim3


# --------------------------------------------------
# 4. Main evaluation pipeline
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sequence", required=True
    )

    parser.add_argument(
        "--input-dir", required=True
    )

    parser.add_argument(
        "--stage",
        choices=["all", "pose", "depth", "sim3"],
        default="all"
    )

    args = parser.parse_args()

    project_scratch = Path(
        os.environ["PROJECT_SCRATCH"]
    )

    output_dir = Path(args.input_dir).resolve()

    gt_dir = (
        project_scratch / "datasets" / "bonn" /
        "rgbd_bonn_dataset" /
        f"rgbd_bonn_{args.sequence}"
    )

    assert output_dir.is_dir(), output_dir
    assert gt_dir.is_dir(), gt_dir

    print("Sequence:", args.sequence)
    print("Prediction directory:", output_dir)
    print("Ground-truth directory:", gt_dir)
    print("Evaluation stage:", args.stage)

    # Camera pose evaluation
    if args.stage in ["all", "pose"]:

        evaluate_pose(
            args.sequence,
            output_dir,
            gt_dir
        )

    # Depth evaluation
    if args.stage in ["all", "depth"]:

        evaluate_depth(
            output_dir,
            gt_dir
        )

    # Sim(3) alignment
    if args.stage in ["all", "sim3"]:

        with open(output_dir / "pose_metrics.json") as f:
            pose_results = json.load(f)

        export_sim3(
            output_dir,
            gt_dir,
            pose_results["ATE_m"]
        )

    print("\n================================")
    print("Evaluation completed successfully")
    print("Sequence:", args.sequence)
    print("Stage:", args.stage)
    print("================================")


if __name__ == "__main__":
    main()
