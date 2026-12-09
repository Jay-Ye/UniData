# UniData

Converters from the **raw** releases of robot, humanoid and egocentric-human datasets to the
[LeRobot v3.0](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) format, with one set of feature keys across
datasets so that the converted data can be mixed without per-source loaders.

UniData is the pre-training data of [Z-sight](https://github.com/Jay-Ye/Z-sight). The converted datasets are on the
Hugging Face Hub in the [UniData collection](https://huggingface.co/collections/Jay-Ye/unidata); this repository is the
code that produced them.

If you find UniData useful, please consider citing [Z-sight](#citation).

| Dataset | Key | Subsets | Video |
|---|---|---|---|
| [EgoDex](https://github.com/apple/ml-egodex) | `egodex` | | re-encoded, downsampled 3x |
| [EgoVerse](https://egoverse.ai) | `egoverse` | `mecka`, `scale`, `aria` | re-encoded |
| [AgiBot World Beta](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta) | `agibotworld` | `gripper`, `dexhand` | copied verbatim |
| [Humanoid Everyday](https://huggingface.co/datasets/USC-PSI-Lab/humanoid-everyday) | `humanoideveryday` | `g1`, `h1` | re-encoded |

A subset is selected with the key `<dataset>_<subset>`, for example `egoverse_mecka`.

## How it works

```
raw files --[converter]--> per-frame dicts --[writer]--> N LeRobot v3 shards --[aggregate]--> one dataset
```

- `unidata/converters/<dataset>.py`: a `BaseConverter` subclass that only knows how to read the raw data
  (`discover`, `dataset_info`, `iter_frames`). Converters whose source already ships one mp4 per episode and camera also
  expose `video_sources` and `iter_rows`.
- `unidata/writers/`: one LeRobot v3 writer with two video modes. `encode` streams frames into SVT-AV1; `copy` copies the
  source mp4 without decoding. `scripts/convert.py` picks the mode per dataset: `copy` only when the source videos already
  have the layout the encoder would produce (modern codec, GOP <= 2, `yuv420p`).
- `unidata/schema/`: the shared feature keys and feature-spec helpers.
- `scripts/`: the pipeline (sharded convert, aggregate, statistics, verify, upload).
- `tools/`: dataset-specific drivers and post steps.

Conversion stores the raw values faithfully and records the per-dimension `names` in `meta/info.json`. Poses are
expressed in the camera frame where the source provides camera extrinsics. Mapping features to state and action
modalities, and normalization, are left to the training code.

## Setup

```bash
pip install -e .            # Python >= 3.10; add ".[humanoideveryday]" for the fingertip tool
export HF_HUB_OFFLINE=1     # the raw data is local
```

Video decoding uses `torchcodec` when it can load (it needs a matching FFmpeg) and falls back to `pyav`.

A Docker image with pinned versions is the alternative; see [`docker/README.md`](docker/README.md):

```bash
UNIDATA_DATA=/data docker/run.sh python scripts/convert.py ...
```

## Pipeline

```bash
# 1. convert into N shards, in parallel
python scripts/convert.py <key> <raw_root> <out> <n_shards> --video-files-size-in-mb 1
# 2. merge the shards into <out>/merged (videos are linked or stream-copied, never re-encoded)
python scripts/aggregate_shards.py <out> --workers 16
# 3. recompute the statistics of the low-dimensional features
python scripts/compute_norm_stats.py <out>/merged
# 4. check the result, optionally against the raw data
python scripts/verify.py <out>/merged --raw <raw_root> --key <key>
# 5. look at it, then upload
python unidata/visualize/visualize.py <out>/merged --source <dataset> --num-episodes 20 --out viz
python scripts/upload_hf.py <out>/merged <owner>/<repo>
```

**Convert.** `n_shards` is the global split of the episode list. `--shards 0-7,16` selects the shards one invocation
converts, so several machines can work on the same `<out>` without coordination. Finished shards are skipped on rerun;
delete a shard directory to redo it. `--max_episodes N` limits the run, `--downsample-ratio R` stores video at 1/R of the
source resolution and rescales the intrinsics, and `DEBUG=1` converts the first episodes in a single process.
`ENC_THREADS` sets the encoder threads per camera (default 2).

**Aggregate.** Rewrites the data tables with global indices, merges tasks, annotation tables and statistics, and packs
videos into files of about `--video-mb` (default 500). `--dest DIR` changes the output directory and `--drop-invalid`
removes episodes whose videos are missing or unreadable.

**Statistics.** Missing values are stored as the sentinel `-1000`, so the `meta/stats.json` written during conversion is
wrong for features that contain it. This step recomputes mean, std, min, max and quantiles for every float feature with
the sentinel excluded, and overwrites those entries in `meta/stats.json`. Do not skip it.

**Verify.** Without `--raw` it checks self-consistency: episode, frame and row counts, and that every episode video
exists and covers its time span. With `--raw` and `--key` it re-runs the converter on sampled episodes and compares the
low-dimensional features exactly and sampled frames by pixel.

## Datasets

### EgoDex

```bash
python scripts/convert.py egodex <raw>/egodex <out>/egodex 96 --video-files-size-in-mb 1 --downsample-ratio 3
```

The 1920x1080 source video is stored at 640x360. Joint poses are stored as position and quaternion in the camera frame;
the camera-to-world extrinsics are kept, so world poses can be recovered.

### EgoVerse

```bash
python scripts/convert.py egoverse_mecka <raw>/egoverse <out>/egoverse_mecka 32 --video-files-size-in-mb 1
python scripts/convert.py egoverse_scale <raw>/egoverse <out>/egoverse_scale 32 --video-files-size-in-mb 1
python scripts/convert.py egoverse_aria  <raw>/egoverse <out>/egoverse_aria  24 --video-files-size-in-mb 1
```

The three capture rigs differ in resolution and hand-keypoint convention, so each is its own dataset.

Upstream re-processed the Aria sessions in July 2026: `obs_keypoints` now holds MANO-fitted joints, the original
Aria-layout joints moved to `obs_aria_keypoints`, and `obs_ee_pose` is derived from the MANO fit. The converter keeps
the Aria layout, so hand keypoints and wrist poses match the published dataset exactly; `observation.ee_pose.*` of a
new conversion differs from the published one, which was converted before that change.

### AgiBot World Beta

The raw observations are about 50 TB, so they are converted one task at a time: `process_tasks.py` downloads the
archives of a task, converts them, collects the shards and deletes the raw files before moving on.

```bash
hf download agibot-world/AgiBotWorld-Beta --repo-type dataset \
    --include "task_info/*" "proprio_stats/*" "parameters/*" --local-dir <raw>/AgiBotWorld-Beta
# proprio_stats and parameters arrive as tar archives (about 265 GB and 1.65 TB); extract them in place
for f in <raw>/AgiBotWorld-Beta/{proprio_stats,parameters}/*.tar; do tar xf "$f" -C "$(dirname "$f")" && rm "$f"; done
python tools/AgiBotWorld-Beta/process_tasks.py --subset gripper \
    --raw-store <raw>/AgiBotWorld-Beta --work <out>/AgiBotWorld-Beta-gripper \
    --n-shards 8 --workers 12 --skip-aggregate
python scripts/aggregate_shards.py <out>/AgiBotWorld-Beta-gripper/collect \
    --dest <out>/AgiBotWorld-Beta-gripper/merged --workers 8 --video-mb 200 --drop-invalid
```

Use `--subset dexhand` for the dexterous-hand tasks. The gripper set keeps the head and the two RGB wrist cameras; the
dexterous-hand set keeps the head camera only. Fisheye cameras and depth are not converted, and the tactile tasks are
skipped. The dataset is gated: accept its terms on the Hub and set `HF_TOKEN`.

`process_tasks.py` deletes the raw observations of a task once it is converted; pass `--keep-raw` to keep them, which
`verify.py --raw` needs.

### Humanoid Everyday

```bash
python scripts/convert.py humanoideveryday_g1 <raw>/HumanoidEveryday <out>/humanoideveryday_g1 24 --video-files-size-in-mb 1
python scripts/aggregate_shards.py <out>/humanoideveryday_g1 --workers 16
python tools/HumanoidEveryday/add_fingertips.py --merged <out>/humanoideveryday_g1/merged --raw <raw>/HumanoidEveryday --robot g1
python scripts/compute_norm_stats.py <out>/humanoideveryday_g1/merged
```

Use `humanoideveryday_h1` and `--robot h1` for the Unitree H1 data. `add_fingertips.py` adds fingertip positions and
wrist poses by forward kinematics; see [`tools/HumanoidEveryday/README.md`](tools/HumanoidEveryday/README.md).

## Feature keys

| Content | Key | Type | Shape |
|---|---|---|---|
| RGB | `observation.images.<cam>` | video | (H, W, 3) |
| Proprioception | `observation.state` | float32 | (D,) |
| Action | `action` | float32 | (D,) |
| Intrinsics | `observation.intrinsics.<cam>` | float32 | (3, 3) |
| Extrinsics, camera to world | `observation.extrinsics.<cam>` | float32 | (4, 4) |
| Hand keypoints | `observation.hand_keypoints.{left,right}` | float32 | (K, 3) |
| Wrist and end-effector pose | `observation.wrist_pose.{left,right}`, `observation.ee_pose.{left,right}` | float32 | (7,) |
| Head pose, eye gaze | `observation.head_pose`, `observation.eye_gaze` | float32 | (7,), (3,) |
| Language | `task`, plus per-frame annotation tables under `meta/` | string | |

Poses are `[x, y, z, qw, qx, qy, qz]`. Dimensions differ per dataset; the keys do not.

## Licenses

The code is released under the Apache License 2.0 (see `LICENSE`). The datasets keep the licenses of their sources:
EgoDex CC BY-NC-ND 4.0, EgoVerse CC BY-SA 4.0, AgiBot World Beta CC BY-NC-SA 4.0, Humanoid Everyday Apache-2.0.
Check the terms of a source before converting or redistributing it.

## Citation

```bibtex
@article{ye2026zsight,
  title  = {Z-sight: Unifying Vision-Language-Action and Latent World Modeling},
  author = {Ye, Junjie and Zhao, Yiqi and Xu, Muchen and Wang, Celina Shiyu and
            Dong, Hao and Ge, Ruohai and Xue, Rong and Kolligs, Benjamin J and
            Dutt, Aditya and Nagavalli, Sasanka and Samad, Nassim A. and
            Sukhatme, Gaurav S. and Deshmukh, Jyotirmoy V. and Wang, Yue and
            Guo, Yuliang},
  journal = {arXiv preprint arXiv:2611.24940},
  year   = {2026}
}
```
