"""FOR ROLE A: make the MonST3R input folders from the agreed frame windows.

For each line "name start stride" in windows.txt, copies the 110 chosen RGB
frames of data/rgbd_bonn_<name> into monst3r_input/rgbd_bonn_<name>/0000.png ...
and writes frame_ids.txt (the Bonn timestamp of every frame, in order).
That frame_ids.txt is what keeps everyone's frame numbers in sync.

    python prepare_monst3r_input.py --data data --windows windows.txt --out monst3r_input
"""
import argparse
import os
import shutil

from eval3d.io import BonnSequence


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder holding the rgbd_bonn_* sequence folders")
    ap.add_argument("--windows", default="windows.txt")
    ap.add_argument("--out", default="monst3r_input")
    ap.add_argument("--num", type=int, default=110)
    a = ap.parse_args()

    for line in open(a.windows):
        if not line.strip() or line.startswith("#"):
            continue
        name, start, stride = line.split()[:3]
        S = name if name.startswith("rgbd_bonn_") else "rgbd_bonn_" + name
        seq = BonnSequence(os.path.join(a.data, S))
        idx = seq.select(None, int(start), int(stride), a.num)
        out = os.path.join(a.out, S)
        os.makedirs(out, exist_ok=True)
        for k, i in enumerate(idx):
            shutil.copy(seq.rgb_path(i), os.path.join(out, f"{k:04d}.png"))
        with open(os.path.join(out, "frame_ids.txt"), "w") as f:
            f.write("\n".join(f"{seq.rgb_ts[i]:.6f}" for i in idx) + "\n")
        print(f"{S}: {len(idx)} frames (Bonn frames {idx[0]}..{idx[-1]}, stride {stride}) -> {out}")


if __name__ == "__main__":
    main()
