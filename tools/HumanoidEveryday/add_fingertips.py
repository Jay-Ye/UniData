"""Post step: add fingertip-keypoint + wrist-pose columns to an already-converted
HumanoidEveryday LeRobot-v3 dataset, via pinocchio forward kinematics.

The released HumanoidEveryday data (and therefore UniData's v3 conversion) carries
only joint angles + arm IK (``actions.{left_angles,right_angles,sol_q}``), NOT
fingertip xyz — the psi-style 48-D hand-keypoint action space needs 5 fingertip
positions per hand. This tool re-reads the raw ``data.json`` (aligned to the v3
episode order via ``HumanoidEverydayConverter.discover``), runs the same FK psi
uses (``fk.HandFK``), and appends four columns to every ``data/chunk-*/*.parquet``:

    observation.hand_keypoints.left   (5,3)  [thumb,index,middle,ring,little] xyz
    observation.hand_keypoints.right  (5,3)
    observation.wrist_pose.left       (7,)   xyz + quat(wxyz)
    observation.wrist_pose.right      (7,)

All in the robot BASE (pelvis) frame — matching psi's HE transform, which builds
deltas in this frame (it never converts HE to camera frame). G1 exposes only
thumb/index/middle tip frames; ring & little are the -1000 IGNORE sentinel (the
egoverse/UniData missing-data convention, so norm-stats drop them). H1 has all 5.

Run AFTER ``scripts/aggregate_shards.py`` (i.e. on ``.../merged``); then re-run
``scripts/compute_norm_stats.py <merged>`` to populate stats for the new columns.

Usage:
    python tools/HumanoidEveryday/add_fingertips.py \
        --merged <out>/humanoideveryday_g1/merged \
        --raw    <raw>/HumanoidEveryday \
        --robot  g1
    # options: --limit-files N (test on first N parquet), --verify-samples N,
    #          --dry-run (compute + verify, write nothing)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np

# --- repo-root bootstrap (this file is tools/HumanoidEveryday/add_fingertips.py) ---
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # local fk.py

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from datasets import Array2D, Dataset, Features, Sequence, Value  # noqa: E402
from lerobot.datasets.utils import load_info, write_info  # noqa: E402

from fk import IGNORE, HandFK  # noqa: E402
from unidata.converters.humanoideveryday import (  # noqa: E402
    HumanoidEverydayConverter,
    _load_data_json,
)
from unidata.schema import naming  # noqa: E402
from unidata.schema.features import array_feature, vector_feature  # noqa: E402

_URDF = {
    "g1": "assets/g1/g1_body29_hand14.urdf",
    "h1": "assets/h1_inspire/h1_inspire.urdf",
}
_KP_NAMES = {"axes": ["fingertip", "xyz"],
             "fingertips": ["thumb", "index", "middle", "ring", "little"]}
_WRIST_NAMES = ["x", "y", "z", "quat_w", "quat_x", "quat_y", "quat_z"]

KP = {s: naming.hand_keypoints_key(s) for s in ("left", "right")}
WP = {s: naming.wrist_pose_key(s) for s in ("left", "right")}
NEW_KEYS = [KP["left"], KP["right"], WP["left"], WP["right"]]

_HERE = os.path.dirname(os.path.abspath(__file__))


def _fk_episode(fk: HandFK, ref: str) -> dict:
    """FK every frame of a raw episode -> stacked arrays (n,5,3) / (n,7)."""
    data = _load_data_json(os.path.join(ref, "data.json"))
    if not data:
        raise RuntimeError(f"empty data.json: {ref}")
    kp_l, kp_r, wp_l, wp_r = [], [], [], []
    for fr in data:
        r = fk.frame(fr)
        kp_l.append(r["keypoints_left"]); kp_r.append(r["keypoints_right"])
        wp_l.append(r["wrist_pose_left"]); wp_r.append(r["wrist_pose_right"])
    return {
        KP["left"]: np.asarray(kp_l, np.float32), KP["right"]: np.asarray(kp_r, np.float32),
        WP["left"]: np.asarray(wp_l, np.float32), WP["right"]: np.asarray(wp_r, np.float32),
    }


def _build_arrow_columns(cols: dict[str, np.ndarray]):
    """Build correctly-typed arrow columns: Array2D(5,3) for keypoints (HF extension
    type, matching ee_pose on disk), fixed_size_list[7] for wrist_pose."""
    feats = Features({
        KP["left"]: Array2D(shape=(5, 3), dtype="float32"),
        KP["right"]: Array2D(shape=(5, 3), dtype="float32"),
        WP["left"]: Sequence(Value("float32"), length=7),
        WP["right"]: Sequence(Value("float32"), length=7),
    })
    ds = Dataset.from_dict({k: cols[k].tolist() for k in NEW_KEYS}, features=feats)
    return ds.data.table  # pyarrow.Table carrying extension metadata on 2-D fields


def _discover_refs(raw: str, robot: str, manifest: str | None) -> list[str]:
    """discover() re-parses every raw data.json (~4 min); cache the sorted ref list
    to a manifest so repeat runs (dry-run, real write, re-run) skip the scan. The
    manifest is keyed by (raw, robot) in its payload and validated on load."""
    import json
    if manifest and os.path.exists(manifest):
        m = json.load(open(manifest))
        if m.get("raw") == os.path.abspath(raw) and m.get("robot") == robot:
            print(f"[discover] loaded {len(m['refs'])} refs from manifest {manifest}", flush=True)
            return m["refs"]
        print(f"[discover] manifest {manifest} stale (raw/robot mismatch); rescanning", flush=True)
    conv = HumanoidEverydayConverter()
    conv.set_subset(robot)
    print(f"[discover] scanning raw {raw} for subset={robot} ...", flush=True)
    refs = conv.discover(raw)
    if manifest:
        json.dump({"raw": os.path.abspath(raw), "robot": robot, "refs": refs},
                  open(manifest, "w"))
        print(f"[discover] wrote manifest {manifest}", flush=True)
    return refs


def process(merged: str, raw: str, robot: str, limit_files: int | None,
            verify_samples: int, dry_run: bool, manifest: str | None) -> None:
    info = load_info(Path(merged))
    total_eps = info["total_episodes"]

    refs = _discover_refs(raw, robot, manifest)
    if len(refs) != total_eps:
        raise SystemExit(
            f"ALIGNMENT ERROR: discover() found {len(refs)} episodes but v3 has "
            f"{total_eps}. Refusing to write (episode_index would misalign).")
    print(f"[discover] {len(refs)} episodes == v3 total_episodes ✓", flush=True)

    fk = HandFK(robot, os.path.join(_HERE, _URDF[robot]))

    files = sorted(glob.glob(os.path.join(merged, "data", "chunk-*", "*.parquet")))
    if limit_files:
        files = files[:limit_files]
    print(f"[write] {len(files)} data parquet file(s)"
          f"{' (DRY RUN)' if dry_run else ''}", flush=True)

    verify_err = []  # (|Δ| FK-wrist vs stored ee_pose) samples
    rng = np.random.default_rng(0)

    for fp in files:
        t = pq.read_table(fp)
        ep_col = t.column("episode_index").to_numpy()
        fr_col = t.column("frame_index").to_numpy()
        n = t.num_rows

        # FK only the episodes present in this file (episodes are contiguous; a
        # boundary episode recomputed in the next file is cheap).
        fk_cache: dict[int, dict] = {}
        for ep in np.unique(ep_col):
            ep = int(ep)
            arrs = _fk_episode(fk, refs[ep])
            fk_cache[ep] = arrs
            # per-episode alignment guard: every stored frame must exist in FK.
            fmax = int(fr_col[ep_col == ep].max())
            if fmax >= len(arrs[WP["left"]]):
                raise SystemExit(
                    f"ALIGNMENT ERROR ep {ep} ({refs[ep]}): v3 frame_index up to "
                    f"{fmax} but raw episode has {len(arrs[WP['left']])} frames.")

        cols = {k: np.empty((n, *fk_cache[int(ep_col[0])][k].shape[1:]), np.float32)
                for k in NEW_KEYS}
        for i in range(n):
            src = fk_cache[int(ep_col[i])]
            fi = int(fr_col[i])
            for k in NEW_KEYS:
                cols[k][i] = src[k][fi]

        # verify: FK wrist xyz vs stored ee_pose translation (same base frame).
        if verify_samples and "observation.ee_pose.left" in t.column_names:
            ee_l = np.asarray(t.column("observation.ee_pose.left").to_pylist(), np.float32)
            pick = rng.choice(n, size=min(verify_samples, n), replace=False)
            for i in pick:
                verify_err.append(float(np.linalg.norm(
                    cols[WP["left"]][i][:3] - ee_l[i][:3, 3])))

        if not dry_run:
            newtbl = _build_arrow_columns(cols)
            for k in NEW_KEYS:
                t = t.append_column(newtbl.schema.field(k), newtbl.column(k))
            pq.write_table(t, fp)
        print(f"  {'(dry) ' if dry_run else ''}{os.path.relpath(fp, merged)}: "
              f"{n} rows, {len(fk_cache)} eps", flush=True)

    if verify_err:
        e = np.asarray(verify_err)
        print(f"[verify] FK-wrist vs stored ee_pose.left |Δ| over {len(e)} rows: "
              f"mean={e.mean():.3f} p50={np.median(e):.3f} p99={np.percentile(e,99):.3f} "
              f"max={e.max():.3f} m", flush=True)
        if e.mean() > 0.30:
            raise SystemExit(
                "VERIFY FAILED: FK wrist far from stored ee_pose — likely episode "
                "misalignment or wrong --robot. Nothing else to do; inspect above.")

    if dry_run:
        print("[done] dry run — no columns written, info.json untouched.")
        return

    # Register the four features in info.json.
    feats = info["features"]
    for s in ("left", "right"):
        feats[KP[s]] = array_feature((5, 3), names=_KP_NAMES)
        feats[WP[s]] = vector_feature(7, names=_WRIST_NAMES)
    write_info(info, Path(merged))
    print(f"[done] added {NEW_KEYS} to parquet + info.json.\n"
          f"       NEXT: python scripts/compute_norm_stats.py {merged}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", required=True, help="path to <dataset>/merged")
    ap.add_argument("--raw", required=True, help="raw HumanoidEveryday root")
    ap.add_argument("--robot", required=True, choices=["g1", "h1"])
    ap.add_argument("--limit-files", type=int, default=None, help="process only first N parquet (test)")
    ap.add_argument("--verify-samples", type=int, default=200, help="rows/file to cross-check vs ee_pose")
    ap.add_argument("--dry-run", action="store_true", help="compute + verify, write nothing")
    ap.add_argument("--manifest", default=None,
                    help="cache/reuse the discover() ref list at this JSON path (skips the ~4min rescan)")
    a = ap.parse_args()
    process(a.merged, a.raw, a.robot, a.limit_files, a.verify_samples, a.dry_run, a.manifest)


if __name__ == "__main__":
    main()
