import argparse
import json
import shutil
import numpy as np

from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation


def prepare_cache(args):

    input_dir = Path(args.input_dir)
    rgb_dir = Path(args.rgb_dir)
    output_dir = Path(args.output_dir)

    # Validate input directories
    assert input_dir.is_dir(), input_dir
    assert rgb_dir.is_dir(), rgb_dir

    # Prevent accidental overwriting
    if output_dir.exists():
        raise FileExistsError(output_dir)

    # Load camera poses and intrinsics
    pred_poses = np.loadtxt(
        input_dir / "pred_traj.txt",
        ndmin=2
    )

    pred_intrinsics = np.loadtxt(
        input_dir / "pred_intrinsics.txt",
        ndmin=2
    )

    num_frames = len(pred_poses)

    assert num_frames > 0
    assert pred_poses.shape == (num_frames, 8)
    assert pred_intrinsics.shape == (num_frames, 9)

    assert np.isfinite(pred_poses).all()
    assert np.isfinite(pred_intrinsics).all()

    # Verify predicted frame indices
    assert np.array_equal(
        pred_poses[:, 0],
        np.arange(num_frames)
    )

    # Original dataset RGB filenames
    rgb_paths = sorted(rgb_dir.glob("*.png"))

    assert len(rgb_paths) == num_frames

    if args.frame_ids:
        frame_ids = [
            line.strip()
            for line in Path(args.frame_ids).read_text().splitlines()
            if line.strip()
        ]
    else:
        frame_ids = [path.name for path in rgb_paths]

    assert len(frame_ids) == num_frames
    assert len(set(frame_ids)) == num_frames

    print("Dataset:", args.dataset)
    print("Sequence:", args.sequence)
    print("Number of frames:", num_frames)

    # Convert camera poses into 4x4 matrices
    poses = np.repeat(
        np.eye(4)[None, :, :],
        num_frames,
        axis=0
    )

    # MonST3R quaternion order: qw, qx, qy, qz
    # SciPy quaternion order: qx, qy, qz, qw
    quaternions = pred_poses[:, [5, 6, 7, 4]]

    assert np.allclose(
        np.linalg.norm(quaternions, axis=1),
        1.0,
        atol=1e-4
    )

    rotations = Rotation.from_quat(
        quaternions
    ).as_matrix()

    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = pred_poses[:, 1:4]

    assert np.allclose(
        rotations.transpose(0, 2, 1) @ rotations,
        np.eye(3),
        atol=1e-6
    )

    assert np.allclose(
        np.linalg.det(rotations),
        1.0,
        atol=1e-6
    )

    # Convert intrinsics to Nx3x3
    intrinsics = pred_intrinsics.reshape(
        num_frames, 3, 3
    )

    assert np.all(intrinsics[:, 0, 0] > 0)
    assert np.all(intrinsics[:, 1, 1] > 0)

    assert np.allclose(
        intrinsics[:, 2, :],
        [0, 0, 1]
    )

    # Load Sim(3) transformation
    sim3_path = input_dir / "sim3.json"

    if sim3_path.exists():

        with open(sim3_path) as f:
            sim3 = json.load(f)

        assert sim3.get("num_frames", sim3.get("n_frames")) == num_frames
        assert np.isfinite(sim3["scale"])
        assert sim3["scale"] > 0

        sim_R = np.asarray(sim3["R"])
        sim_t = np.asarray(sim3["t"])

        assert sim_R.shape == (3, 3)
        assert sim_t.shape == (3,)
        assert np.isfinite(sim_R).all()
        assert np.isfinite(sim_t).all()

        assert np.allclose(
            sim_R.T @ sim_R,
            np.eye(3),
            atol=1e-6
        )

        assert np.isclose(
            np.linalg.det(sim_R),
            1.0,
            atol=1e-6
        )


    # Statistics for validation
    depth_min = float("inf")
    depth_max = float("-inf")

    conf_min = float("inf")
    conf_max = float("-inf")

    cleaned_invalid = 0
    dynamic_pixels = 0
    enlarged_dynamic_pixels = 0
    total_pixels = 0

    expected_shape = None

    # Validate every frame before copying
    print("\nValidating all frames...")

    for i in range(num_frames):

        rgb = np.asarray(Image.open(
            input_dir / f"frame_{i:04d}.png"
        ))

        depth = np.load(
            input_dir / f"frame_{i:04d}.npy"
        )

        conf = np.load(
            input_dir / f"init_conf_{i}.npy"
        )

        conf_cleaned = np.load(
            input_dir / f"conf_{i}.npy"
        )

        dynmask = np.asarray(Image.open(
            input_dir / f"dynamic_mask_{i}.png"
        ))

        dynmask_enlarged = np.asarray(Image.open(
            input_dir /
            f"enlarged_dynamic_mask_{i}.png"
        ))

        # Validate image dimensions
        assert rgb.ndim == 3, i
        assert rgb.shape[2] == 3, i
        assert rgb.dtype == np.uint8, i

        H, W = rgb.shape[:2]

        if expected_shape is None:
            expected_shape = (H, W)

        assert (H, W) == expected_shape, i

        # All maps must have matching dimensions
        for data in [
            depth,
            conf,
            conf_cleaned,
            dynmask,
            dynmask_enlarged
        ]:
            assert data.shape == (H, W), i

        # Validate depth
        assert depth.dtype == np.float32, i
        assert np.isfinite(depth).all(), i
        assert np.all(depth > 0), i

        # Validate initial confidence
        assert conf.dtype == np.float32, i
        assert np.isfinite(conf).all(), i

        # Cleaned confidence may contain -inf
        assert conf_cleaned.dtype == np.float32, i
        assert not np.isnan(conf_cleaned).any(), i
        assert not np.isposinf(conf_cleaned).any(), i

        # Validate binary masks
        assert dynmask.dtype == np.uint8, i
        assert dynmask_enlarged.dtype == np.uint8, i

        assert np.isin(dynmask, [0, 255]).all(), i

        assert np.isin(
            dynmask_enlarged, [0, 255]
        ).all(), i

        # Enlarged mask must contain original mask
        assert np.all(
            dynmask_enlarged >= dynmask
        ), i

        # Accumulate statistics
        depth_min = min(depth_min, float(depth.min()))
        depth_max = max(depth_max, float(depth.max()))

        conf_min = min(conf_min, float(conf.min()))
        conf_max = max(conf_max, float(conf.max()))

        cleaned_invalid += np.isneginf(
            conf_cleaned
        ).sum()

        dynamic_pixels += np.count_nonzero(
            dynmask
        )

        enlarged_dynamic_pixels += np.count_nonzero(
            dynmask_enlarged
        )

        total_pixels += H * W

        if (i + 1) % 10 == 0:
            print(
                f"Validated {i + 1}/{num_frames} frames"
            )

    print("All frames passed validation")

    # Write to a temporary directory first
    # This avoids leaving an incomplete final cache
    temp_dir = output_dir.with_name(
        output_dir.name + ".partial"
    )

    if temp_dir.exists():
        raise FileExistsError(temp_dir)

    temp_dir.mkdir(parents=True)

    try:

        print("\nCopying prediction files...")

        for i in range(num_frames):

            file_mapping = {
                f"frame_{i:04d}.png":
                    f"rgb_{i:04d}.png",

                f"frame_{i:04d}.npy":
                    f"depth_{i:04d}.npy",

                f"init_conf_{i}.npy":
                    f"conf_{i:04d}.npy",

                f"conf_{i}.npy":
                    f"conf_cleaned_{i:04d}.npy",

                f"dynamic_mask_{i}.png":
                    f"dynmask_{i:04d}.png",

                f"enlarged_dynamic_mask_{i}.png":
                    f"dynmask_enlarged_{i:04d}.png"
            }

            for source, destination in file_mapping.items():

                shutil.copy2(
                    input_dir / source,
                    temp_dir / destination
                )

        # Save camera poses as Nx16
        np.savetxt(
            temp_dir / "poses.txt",
            poses.reshape(num_frames, 16),
            fmt="%.12f"
        )

        # Save camera intrinsics as Nx3x3
        np.save(
            temp_dir / "intrinsics.npy",
            intrinsics
        )

        # Save original RGB filenames
        with open(temp_dir / "frame_ids.txt", "w") as f:

            for frame_id in frame_ids:
                f.write(frame_id + "\n")

        # Copy Sim(3) without modifying it
        if sim3_path.exists():
            shutil.copy2(
                sim3_path,
                temp_dir / "sim3.json"
            )

        # Document all cache conventions
        metadata = {
            "cache_version": "1.0",
            "dataset": args.dataset,
            "sequence": args.sequence,
            "num_frames": num_frames,

            "image_height": expected_shape[0],
            "image_width": expected_shape[1],

            "rgb_dtype": "uint8",
            "rgb_color_order": "RGB",

            "depth_dtype": "float32",
            "depth_type": "camera_z_depth",
            "depth_units": "monst3r_native_scale",
            "depth_aligned": False,

            "confidence_source": "initial_confidence",
            "confidence_cleaned_source":
                "monst3r_pointcloud_cleaning",

            "confidence_cleaned_invalid_value":
                "negative_infinity",

            "confidence_is_probability": False,

            "dynamic_mask_static_value": 0,
            "dynamic_mask_dynamic_value": 255,

            "pose_convention": "camera_to_world",
            "pose_coordinate_frame": "monst3r_world",
            "pose_file_shape": [num_frames, 16],
            "pose_matrix_shape": [4, 4],
            "pose_storage_order": "row_major",

            "intrinsics_shape": [num_frames, 3, 3],

            "frame_ids_format":
                ("original_timestamp_one_per_line" if args.frame_ids else "original_rgb_filename_one_per_line"),

            "sim3_applied": False,
            "sim3_convention":
                "p_target = scale * R @ p_source + t",

            "statistics": {
                "depth_min": depth_min,
                "depth_max": depth_max,

                "confidence_min": conf_min,
                "confidence_max": conf_max,

                "cleaned_invalid_percentage":
                    float(100 * cleaned_invalid /
                          total_pixels),

                "dynamic_pixel_percentage":
                    float(100 * dynamic_pixels /
                          total_pixels),

                "enlarged_dynamic_pixel_percentage":
                    float(100 * enlarged_dynamic_pixels /
                          total_pixels)
            }
        }

        with open(temp_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)

        # Verify expected number of files
        expected_files = 6 * num_frames + 4 + int(sim3_path.exists())

        actual_files = len(
            list(temp_dir.iterdir())
        )

        assert actual_files == expected_files

        # Publish completed cache
        temp_dir.rename(output_dir)

    except Exception:

        # Remove incomplete temporary cache
        shutil.rmtree(temp_dir)
        raise

    print("\n================================")
    print("Cache created successfully")
    print("Sequence:", args.sequence)
    print("Frames:", num_frames)
    print("Pose shape:", poses.shape)
    print("Intrinsics shape:", intrinsics.shape)
    print("Total files:", expected_files)

    print("\nStatistics:")
    print(json.dumps(metadata["statistics"], indent=4))

    print("\nCache directory:", output_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--rgb-dir", required=True)
    parser.add_argument("--frame-ids", default=None)
    parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()

    prepare_cache(args)
