# HumanoidEveryday — fingertip FK post step

Adds the **48-D hand-keypoint** inputs (5 fingertip xyz + wrist pose per
hand) to an already-converted HumanoidEveryday LeRobot-v3 dataset, so HE can join
the unified 48-D hand-action mix alongside egodex / egoverse.

## Why this is a separate post step

The released HumanoidEveryday data carries only joint **angles** + the arm IK
solution (`actions.{left_angles, right_angles, sol_q}`) — **no fingertip
positions**. The main converter (`unidata/converters/humanoideveryday.py`) keeps
the arm action (`sol_q`), wrist EE poses, and joint states, but there are no tips
to keep. [Psi0](https://github.com/physical-superintelligence-lab/Psi0) synthesizes the tips via
**pinocchio forward kinematics** on the Unitree G1 / H1(+inspire) URDF (`scripts/data/raw_he_to_psi0.py`);
this tool reproduces that FK exactly and writes the results back into the v3
dataset.

## What it writes

Four columns appended to every `data/chunk-*/*.parquet`, registered in
`meta/info.json`:

| column | shape | contents |
|---|---|---|
| `observation.hand_keypoints.left`  | (5,3) | `[thumb, index, middle, ring, little]` fingertip xyz |
| `observation.hand_keypoints.right` | (5,3) | same |
| `observation.wrist_pose.left`      | (7,)  | wrist xyz(3) + quat wxyz(4) |
| `observation.wrist_pose.right`     | (7,)  | same |

- **Frame:** robot **base (pelvis)** frame — matches Psi0's HE transform, which
  builds deltas in this frame (Psi0 never converts HE to camera frame, unlike
  egodex/egoverse which are camera-frame). `observation.head_rmat` (already in v3)
  is available if a downstream builder wants to rotate into a head-aligned frame.
- **Missing tips:** the **G1** URDF exposes only thumb/index/middle tip frames, so
  `ring` & `little` are the `-1000.0` `IGNORE` sentinel (egoverse/UniData
  missing-data convention → `compute_norm_stats.py` drops them). **H1** has all 5.
- Column keys/shape mirror `unidata/converters/egoverse.py`
  (`hand_keypoints_key` / `wrist_pose_key`), so training code can treat HE like the
  other hand datasets (with its own tip indices).

## Alignment

Output `episode_index` equals the index into `HumanoidEverydayConverter.discover()`
(sorted, HF-filtered episode list); `frame_index` is `data.json` order. The tool
re-runs `discover()`, asserts `len == meta total_episodes`, and per episode asserts
every stored `frame_index` exists in the raw episode. It also **cross-checks** FK
wrist xyz against the stored `observation.ee_pose.*` translation (same base frame)
and aborts if they diverge (wrong `--robot` / misalignment).

## Usage

```bash
# 1. deps
pip install pin            # or: pip install -e '.[humanoideveryday]'

# 2. run per robot subset, on the aggregated `merged` dir
python tools/HumanoidEveryday/add_fingertips.py \
    --merged <out>/humanoideveryday_g1/merged \
    --raw    <raw>/HumanoidEveryday --robot g1

python tools/HumanoidEveryday/add_fingertips.py \
    --merged <out>/humanoideveryday_h1/merged \
    --raw    <raw>/HumanoidEveryday --robot h1

# 3. recompute stats so the new float columns get norm stats
python scripts/compute_norm_stats.py <out>/humanoideveryday_g1/merged
python scripts/compute_norm_stats.py <out>/humanoideveryday_h1/merged
```

Options: `--dry-run` (compute + verify, write nothing), `--limit-files N` (first N
parquet, for testing), `--verify-samples N` (rows/file cross-checked vs `ee_pose`,
default 200). Re-running is idempotent per column set but will error if a column
already exists — remove it first or re-aggregate.

## Assets

`assets/{g1/g1_body29_hand14.urdf, h1_inspire/h1_inspire.urdf}` — Unitree URDFs
copied from Psi0 `real/assets/`. Only the kinematic tree is used
(`pin.buildModelFromUrdf`), so the mesh `.STL` files are **not** needed.

## Provenance

FK constants (link frames, `OFFSETS_G1`, `convert_h1_hand`, `MIMIC_JOINTS_H1`,
joint orderings) are ported verbatim from Psi0 `raw_he_to_psi0.py`
(`build_action_pose_g1/h1`). See `fk.py`.
