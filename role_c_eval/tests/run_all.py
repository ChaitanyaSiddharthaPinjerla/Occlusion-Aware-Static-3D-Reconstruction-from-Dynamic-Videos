"""End-to-end test on the synthetic scene. Every check has a known right answer.

    python tests/run_all.py            (takes ~30 s)
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from eval3d.geometry import (backproject, sim3_matrix, transform, umeyama,  # noqa: E402
                             apply_sim3_to_poses, voxel_downsample, T_ROS, T_M, quat_to_rot)
from eval3d.io import BonnSequence, load_poses_txt, save_poses_txt, write_ply  # noqa: E402
from PIL import Image  # noqa: E402

W = "/tmp/role_c_test"
SEQ = os.path.join(W, "synthetic_seq")
SCAN = os.path.join(W, "gt_scan_synthetic.npy")
OK = []


def run(*args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout, r.stderr)
        raise SystemExit(f"FAILED: {' '.join(args)}")
    return r.stdout


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    OK.append(cond)


def main():
    subprocess.run(["rm", "-rf", W])
    run("tests/make_synthetic.py", "--out", SEQ, "--frames", "60")

    # 1. Official Bonn formula matches the dataset's own script on its example pose.
    q = np.array([0.315971, -2.12211, 1.36195, -0.222249, 0.0102722, -0.298052, 0.928259])
    T0 = np.eye(4); T0[:3, :3] = quat_to_rot(q[3:]); T0[:3, 3] = q[:3]
    from eval3d.geometry import CONVENTIONS
    check("Bonn official transform = T_ros*T0*T_ros*T_m",
          np.allclose(CONVENTIONS["bonn_official"](T0), T_ROS @ T0 @ T_ROS @ T_M))

    # 2. Alignment check picks the right convention.
    out = run("check_alignment.py", "--seq", SEQ, "--gt", SCAN)
    check("check_alignment picks 'raw' + depth/5000", "BEST: --convention raw --depth-scale 5000" in out)

    # 3. Per-sequence ground truth.
    gtp = os.path.join(W, "gt", "synthetic_seq.npz")
    run("prepare_sequence_gt.py", "--seq", SEQ, "--gt", SCAN, "--convention", "raw", "--out", gtp)
    g = np.load(gtp)
    P, obs, rev, fv = g["points"].astype(float), g["observed"], g["revealed"], g["first_visible"]
    R = P[rev]
    check("revealed set is non-empty", rev.sum() > 1000, f"({rev.sum()} pts)")
    check("no revealed points in the static pillar's shadow", (R[:, 0] < 1.5).sum() == 0)
    check("revealed points lie behind the person's path (x >= 1.75)", R[:, 0].min() >= 1.75)

    # 4. Fake cache with oracle dynamic mask.
    fake = os.path.join(W, "cache_fake", "synthetic_seq")
    run("make_fake_cache.py", "--seq", SEQ, "--gt", SCAN, "--convention", "raw", "--out", fake)
    from PIL import Image
    m0 = np.asarray(Image.open(os.path.join(fake, "dynmask_0000.png"))) > 0
    check("oracle dynamic mask finds the person in frame 0", 2000 < m0.sum() < 100000, f"({m0.sum()} px)")

    # 5. Sim(3): hide the poses behind a random similarity, make sure it comes back.
    s_true, ang = 0.37, 0.8
    R_true = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    t_true = np.array([1.0, -2.0, 0.5])
    T_scan = load_poses_txt(os.path.join(fake, "poses.txt"))
    # world_pred = inverse similarity of scan frame
    T_pred = apply_sim3_to_poses(1 / s_true, R_true.T, -(R_true.T @ t_true) / s_true, T_scan)
    pc = os.path.join(W, "cache_pred", "synthetic_seq")
    os.makedirs(pc, exist_ok=True)
    save_poses_txt(os.path.join(pc, "poses.txt"), T_pred)
    subprocess.run(["cp", os.path.join(fake, "frame_ids.txt"), pc])
    out = run("fit_sim3.py", "--cache", pc, "--seq", SEQ, "--convention", "raw")
    sim = json.load(open(os.path.join(pc, "sim3.json")))
    check("Sim(3) recovers scale", abs(sim["scale"] - s_true) < 1e-3, f"({sim['scale']:.4f} vs {s_true})")
    check("ATE after alignment ~0", sim["ate_rmse_m"] < 1e-3, f"({sim['ate_rmse_m'] * 100:.3f} cm)")

    # 6. Three fake 'methods' with known behaviour.
    res = os.path.join(W, "results")
    seq = BonnSequence(SEQ, convention="raw")
    # (a) 'ours' = perfect static map: observed reference points, accepted 5 frames after first visible
    Pa = P[obs]
    vs = 0.02
    keys = np.floor(Pa / vs).astype(np.int64)
    acc = fv[obs] + 5
    d = os.path.join(res, "ours", "synthetic_seq"); os.makedirs(d, exist_ok=True)
    write_ply(os.path.join(d, "static.ply"), Pa)
    np.savez(os.path.join(d, "accept_log.npz"), voxel_key=keys, voxel_size=vs, xyz=Pa,
             first_seen_frame=fv[obs], accept_frame=acc, final_state=np.ones(len(Pa), np.int8))
    json.dump({"s_per_frame": 0.05}, open(os.path.join(d, "runtime.json"), "w"))
    # (b) 'native_masking' = all sensor depth fused, person included (ghosts)
    pts = []
    for i in range(len(seq)):
        Pc, _ = backproject(seq.depth(i), seq.K, stride=2)
        pts.append(transform(seq.pose_scan(i), Pc))
    Pb = voxel_downsample(np.concatenate(pts), vs)
    d = os.path.join(res, "native_masking", "synthetic_seq"); os.makedirs(d, exist_ok=True)
    write_ply(os.path.join(d, "static.ply"), Pb)
    # (c) 'temporal_voting' = perfect map but the revealed region never gets in
    Pc_ = P[obs & ~rev]
    d = os.path.join(res, "temporal_voting", "synthetic_seq"); os.makedirs(d, exist_ok=True)
    write_ply(os.path.join(d, "static.ply"), Pc_)

    run("evaluate.py", "--results-root", res, "--gt-dir", os.path.join(W, "gt"))
    M = {m: json.load(open(os.path.join(res, m, "synthetic_seq", "metrics.json")))
         for m in ("ours", "native_masking", "temporal_voting")}
    a, b, c = M["ours"], M["native_masking"], M["temporal_voting"]
    check("perfect map: accuracy < 0.5 cm", a["accuracy_cm"] < 0.5, f"({a['accuracy_cm']:.3f})")
    check("perfect map: contamination ~0%", a["contamination"] < 0.5, f"({a['contamination']:.2f}%)")
    check("perfect map: completion ratio 100%", a["completion_ratio"] > 99.9, f"({a['completion_ratio']:.2f}%)")
    check("perfect map: revealed recall 100%", a["revealed_recall"] > 99.9, f"({a['revealed_recall']:.2f}%)")
    check("perfect map: recovery delay = 5 frames", abs(a["recovery_delay_frames"] - 5) < 1e-6,
          f"({a['recovery_delay_frames']:.2f})")
    check("ghost map: contamination clearly higher", b["contamination"] > 3, f"({b['contamination']:.2f}%)")
    check("no-revealed map: revealed recall low", c["revealed_recall"] < 15, f"({c['revealed_recall']:.2f}%)")
    check("no-revealed map: completion ratio drops", c["completion_ratio"] < a["completion_ratio"],
          f"({c['completion_ratio']:.2f}%)")

    # 6b. Role A path: prepare_monst3r_input -> fake MonST3R output (w-first quaternions!) -> converter -> sim3
    from eval3d.geometry import rot_to_quat
    syn = os.path.join(W, "data_named", "rgbd_bonn_syn")
    os.makedirs(os.path.dirname(syn), exist_ok=True)
    subprocess.run(["cp", "-r", SEQ, syn])
    with open(os.path.join(W, "win.txt"), "w") as f:
        f.write("syn 10 2\n")
    run("prepare_monst3r_input.py", "--data", os.path.join(W, "data_named"), "--windows", os.path.join(W, "win.txt"),
        "--out", os.path.join(W, "monst3r_input"), "--num", "20")
    ids = open(os.path.join(W, "monst3r_input", "rgbd_bonn_syn", "frame_ids.txt")).read().split()
    check("prepare_monst3r_input picks frames 10,12,..,48", len(ids) == 20 and abs(float(ids[1]) - (1000 + 12 / 30)) < 1e-4)
    seq2 = BonnSequence(syn, convention="raw")
    sel = seq2.indices_from_ids(ids)
    mo = os.path.join(W, "fake_monst3r_out")
    os.makedirs(mo, exist_ok=True)
    Tw = apply_sim3_to_poses(1 / s_true, R_true.T, -(R_true.T @ t_true) / s_true,
                             np.stack([seq2.pose_scan(i) for i in sel]))
    lines = []
    for k, i in enumerate(sel):
        np.save(os.path.join(mo, f"frame_{k:04d}.npy"), seq2.depth(i) / s_true)
        np.save(os.path.join(mo, f"conf_{k}.npy"), np.ones((480, 640), np.float32))
        Image.fromarray(np.zeros((480, 640), np.uint8)).save(os.path.join(mo, f"dynamic_mask_{k}.png"))
        qx, qy, qz, qw = rot_to_quat(Tw[k][:3, :3])
        lines.append(f"{k}.0 " + " ".join(map(str, Tw[k][:3, 3])) + f" {qw} {qx} {qy} {qz}")
    open(os.path.join(mo, "pred_traj.txt"), "w").write("\n".join(lines) + "\n")
    np.savetxt(os.path.join(mo, "pred_intrinsics.txt"), np.tile(seq2.K.reshape(1, 9), (len(sel), 1)))
    cc = os.path.join(W, "cache_conv", "rgbd_bonn_syn")
    run("monst3r_to_cache.py", "--monst3r-out", mo, "--frame-ids",
        os.path.join(W, "monst3r_input", "rgbd_bonn_syn", "frame_ids.txt"), "--out", cc)
    run("fit_sim3.py", "--cache", cc, "--seq", syn, "--convention", "raw")
    sim = json.load(open(os.path.join(cc, "sim3.json")))
    check("MonST3R converter: w-first quaternions handled, scale recovered",
          abs(sim["scale"] - s_true) < 1e-3 and sim["ate_rmse_m"] < 1e-3, f"(scale {sim['scale']:.4f})")
    Tc = load_poses_txt(os.path.join(cc, "poses.txt"))
    check("MonST3R converter: rotations preserved exactly", np.allclose(Tc[:, :3, :3], Tw[:, :3, :3], atol=1e-6))

    # 7. Tables
    out = run("make_tables.py", "--results-root", res, "--out", os.path.join(W, "tables"))
    tex = open(os.path.join(W, "tables", "main_table.tex")).read()
    check("LaTeX table written with bold best values", "\\textbf" in tex and "Ours" in tex)
    print("\n" + out)
    print(f"{sum(OK)}/{len(OK)} checks passed")
    sys.exit(0 if all(OK) else 1)


if __name__ == "__main__":
    main()
