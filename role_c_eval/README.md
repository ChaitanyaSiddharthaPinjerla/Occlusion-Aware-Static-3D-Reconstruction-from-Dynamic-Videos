# Role C toolkit: ground truth and evaluation

Everything Role C needs: load the Bonn laser scan, align it with the cameras, work out
which points were seen (G_obs) and which were revealed (R), score every method with the
7 proposal metrics, and produce the LaTeX tables.

It is tested end to end on a synthetic room with a known answer:
`python tests/run_all.py` should print `20/20 checks passed`.

Only needs `numpy scipy pillow pandas`. No GPU anywhere.

---

## 0. Set up on Great Lakes (once)

```bash
cd /scratch/<course scratch folder>/$USER          # not $HOME: the data is big
# copy this folder here (scp / git), then:
cd role_c_eval
module load python                                 # `module avail python` to see versions
python -m venv env && source env/bin/activate
pip install -r requirements.txt
python tests/run_all.py                            # must say 20/20
```

## 1. Download the data

```bash
mkdir -p data && cd data
B=https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019
wget $B/rgbd_bonn_groundtruth_1mm_section.zip && unzip -q rgbd_bonn_groundtruth_1mm_section.zip
for s in balloon balloon2 crowd crowd2 moving_obstructing_box placing_obstructing_box \
         removing_obstructing_box person_tracking synchronous static; do
  wget -q $B/rgbd_bonn_$s.zip && unzip -q rgbd_bonn_$s.zip && rm rgbd_bonn_$s.zip
done
cd ..
```
`rgbd_bonn_static` is 5.8 GB; download it last. Each sequence folder has
`rgb/ depth/ rgb.txt depth.txt groundtruth.txt`.

## 2. Shrink the scan (once, ~10-20 min)

```bash
python prepare_gt.py --ply data/<the .ply inside the zip> --voxel 0.01 --out data/gt_scan_1cm.npy
```

## 3. Check the alignment. Do this before anything else.

```bash
python check_alignment.py --seq data/rgbd_bonn_balloon --gt data/gt_scan_1cm.npy --out-ply align.ply
```
It tries every pose convention and depth scale and prints the best one. Expected:
**`--convention bonn_official --depth-scale 5000`**, with a median of about 1-2 cm.
If not, stop and debug: nothing later is valid until this passes. Open `align.ply`
(grey = scan, red = sensor points) in MeshLab or CloudCompare to look at it.
If a different convention wins, pass that `--convention` to every later step.

The official transform, from the dataset page, is `T_scan = T_ROS · T_gt · T_ROS · T_m`.
It is implemented in `eval3d/geometry.py`.

## 4. Per-sequence ground truth (G_obs and R)

```bash
python prepare_sequence_gt.py --seq data/rgbd_bonn_balloon --gt data/gt_scan_1cm.npy \
    --frame-ids cache/bonn/rgbd_bonn_balloon/frame_ids.txt --out gt/rgbd_bonn_balloon.npz --debug-ply
# or all sequences as a CPU job array:
sbatch slurm/prepare_gt.sbatch
```
**Use exactly the frames in Role A's cache (`frame_ids.txt`).** Then "frame 12" means the
same thing in your files and in Role B's `accept_log.npz`. Until the cache exists, use
`--start 30 --num 110` and rerun once it does.

`_debug.ply` colours: grey = never seen, blue = seen (G_obs), orange = revealed (R).
Check that the orange regions sit behind where people stood.

How it decides, per frame and per scan point (ground-truth pose, sensor depth `d`, point depth `z`):

| Case | Rule | Used for |
|---|---|---|
| visible | `abs(z - d) < max(5 cm, 2% z)` | G_obs, first_visible |
| occluded by a moving thing | `d < z - tol` **and** the occluding sensor point is > 10 cm from the scan | R |
| occluded by static structure | `d < z - tol`, occluder is on the scan | ignored (never "revealed") |

R = seen at least once, and hidden by a moving thing in >= 3 frames before it was first seen.

## 5. Sim(3) alignment for MonST3R (with Role A)

```bash
python fit_sim3.py --cache cache/bonn/rgbd_bonn_balloon --seq data/rgbd_bonn_balloon
```
This writes `sim3.json` (`p_scan = scale * R @ p_monst3r + t`) and prints ATE after
alignment, which is Role A's backbone number. Role B applies `sim3.json` **before**
fusion, so the 2 cm voxels are real centimetres.

## 6. Evaluate and make the tables

Final report tables (Main 6 / 4 untuned / separate block / ablations): `python make_report_tables.py --results-root results --out tables`


```bash
python evaluate.py --results-root results --gt-dir gt     # writes results/<method>/<seq>/metrics.json
python make_tables.py --results-root results --out tables --exclude-seq rgbd_bonn_static
```
Gives `tables/main_table.tex`, `per_sequence.tex`, `summary.csv` and `per_sequence.csv`.
The best value in each column is in bold. Report the static sequence separately as the
sanity check.

---

## What other roles must give you (paste this in the group chat)

```
results/<method>/<sequence>/
    static.ply        final static cloud, IN THE SCAN FRAME, metres (sim3.json already applied)
    accept_log.npz    one row per voxel that was ever a candidate:
                        xyz             (N,3) float  voxel centre, scan frame
                        accept_frame    (N,)  int    frame index it entered the map, -1 if never
                        first_seen_frame(N,)  int
                        final_state     (N,)  int8   1 = in the final map, 0 = not
                        voxel_size      scalar       0.02
    runtime.json      {"s_per_frame": 0.12}   fusion time only (optional)
<method> = native_masking | temporal_voting | mask_aggregation | ours | ablation names
Frame indices = position in the cache's frame_ids.txt (0, 1, 2, ...).
```
Baselines with no notion of acceptance time can skip `accept_log.npz`. Recovery delay then
shows as "--".

---

## FOR ROLE A: MonST3R on the agreed windows -> cache

`windows.txt` lists the agreed frames for each sequence: `name start stride`, 110 frames each.
Frames 30-139 have no movement in crowd and the box sequences, so those use other windows.

```bash
# 1. input folders (needs the Bonn rgb/ folders) + frame_ids.txt per sequence
python prepare_monst3r_input.py --data data --windows windows.txt --out monst3r_input
# 2. run MonST3R on Great Lakes (from the team repo's monst3r/ folder)
sbatch --array=0-8 ../role_c_eval/slurm/run_monst3r.sbatch
# 3. convert every output to the shared cache format
for S in $(awk '!/^#/{print "rgbd_bonn_"$1}' windows.txt); do
  python monst3r_to_cache.py --monst3r-out ../monst3r/demo_tmp/$S \
      --frame-ids monst3r_input/$S/frame_ids.txt --out cache/bonn/$S
  python fit_sim3.py --cache cache/bonn/$S --seq data/$S --fix fixes/$S.json   # sim3.json + ATE
done
```
**Quaternion warning:** MonST3R's `pred_traj.txt` stores `index tx ty tz qw qx qy qz` (w first).
Standard TUM tools expect x first. `monst3r_to_cache.py` handles this; never feed `pred_traj.txt`
to a TUM tool directly.
Get ATE from `fit_sim3.py`, which matches frames by timestamp. MonST3R's own `prepare_bonn.py` cuts
`groundtruth.txt` by row number (`gt[30:140]`), which only lines up if there is exactly one pose row per image.

## Stand-in cache for Roles B and D (today)

```bash
python make_fake_cache.py --seq data/rgbd_bonn_balloon --gt data/gt_scan_1cm.npy \
    --out cache_fake/bonn/rgbd_bonn_balloon --start 30 --num 110
```
Same format as Role A's cache, built from sensor depth and ground-truth poses, with an
"oracle" dynamic mask. `sim3.json` is the identity. Share it so B and D can build now.

## Known limitations (good for the report)
* Lens distortion is ignored (it is small on Bonn, and MonST3R ignores it too).
* Parts of the room the scanner never captured (windows, behind the scanner) can look
  "dynamic" to the R test. The 3-frame minimum and the debug PLY are there to catch this.
* The 5 cm visibility tolerance follows τ. Try `--tol-abs 0.03` to show that R is stable.

## Files
```
eval3d/geometry.py    poses, Bonn constants, projection, Umeyama, voxels
eval3d/io.py          PLY reader (huge ASCII ok), Bonn sequence loader, cache format
eval3d/visibility.py  visible / occluded / revealed logic, oracle dynamic mask
eval3d/metrics.py     the 7 metrics
prepare_gt.py  check_alignment.py  prepare_sequence_gt.py  fit_sim3.py
evaluate.py  make_tables.py  make_fake_cache.py  slurm/prepare_gt.sbatch
tests/make_synthetic.py  tests/run_all.py
```
