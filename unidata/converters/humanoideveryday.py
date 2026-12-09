"""HumanoidEveryday (HE_RAW) -> LeRobot v3.

Raw layout::

    HE_RAW/<Category>/<task>_<robot>/episode_N/{data.json, color/frame_*.jpg}

``data.json`` is a list of per-frame dicts. Relevant fields:
  - ``image``                 : "color/frame_NNNNNN.jpg"
  - ``action.joint_angles``   : flat 14-dim arm command (left 7 + right 7)
  - ``states.{arm_state(14), leg_state(15), hand_state(14), imu, odometry}``
  - ``actions.{left_pose(4x4), right_pose(4x4), head_rmat(3x3)}``
  - ``robot_type``            : "g1" | "h1"

Depth is intentionally dropped. Intrinsics are hard-coded per robot (the raw
data has no calibration), matching AnyData's converter.
"""
from __future__ import annotations

import json
import os
from glob import glob
from typing import Any, Iterator

import numpy as np

from unidata.converters.base import BaseConverter, DatasetInfo
from unidata.converters.utils import read_rgb
from unidata.schema import naming
from unidata.schema.features import (
    array_feature,
    intrinsics_feature,
    vector_feature,
    video_feature,
)

CAM = "head"
FPS = 30

# (fx, fy, cx, cy) per robot — from AnyData humanoideveryday.py.
_INTRINSICS = {
    "G1": (389.07278, 389.07278, 321.61887, 238.43630),
    "H1": (392.03189, 392.03189, 320.19580, 235.58174),
}

_IMU_NAMES = (
    [f"quat_{c}" for c in "wxyz"]
    + [f"acc_{c}" for c in "xyz"]
    + [f"gyro_{c}" for c in "xyz"]
    + [f"rpy_{c}" for c in "rpy"]
)

# HumanoidEveryday ships TWO humanoids with DIFFERENT state widths -- so the schema
# is declared per robot (not inferred from episode 0). Verified by scanning all raw
# task zips: robot_type "g1" -> leg 15 / hand 14 (state 43); h1 (robot_type field is
# null) -> leg 13 / hand 12 (state 39). action (sol_q) is 14 (7 left + 7 right) for
# both. Reached via the dataset key humanoideveryday_g1 / humanoideveryday_h1.
ACTION_DIM = 14
_ROBOT_CONFIG = {
    "g1": {"robot_type": "G1", "arm": 14, "leg": 15, "hand": 14, "res": (480, 640)},
    "h1": {"robot_type": "H1", "arm": 14, "leg": 13, "hand": 12, "res": (480, 640)},
}


# Whole tasks excluded to mirror the official HF LeRobot release
# our set matches HF exactly (g1 4064 / h1 4885):
#   * close_a_kettle_lid : a duplicate extraction of close_a_kettle_lid_g1 (HF keeps
#     only the _g1/_h1 variants);
#   * hand_over_duck_toy_g1, squeeze_a_pillow : curated out of the HF release;
#   * pick_and_place_* (10 h1 tasks) : partial IMU (quaternion/accelerometer empty),
#     dropped by HF (we CAN convert them via _imu_vec, but exclude them to match HF).
_HF_EXCLUDED_TASKS = frozenset({
    "close_a_kettle_lid", "hand_over_duck_toy_g1", "squeeze_a_pillow",
    "pick_and_place_cup_in_container", "pick_and_place_eraser_in_container",
    "pick_and_place_orange_duster", "pick_and_place_orange_duster_2_a_container",
    "pick_and_place_orange_duster_on_a_levelup", "pick_and_place_rubix",
    "pick_and_place_rubix_2_small_box", "pick_and_place_soft_animal",
    "pick_and_place_soft_animal_2_small_box", "pick_and_place_stuffed_animal_on_a_levelup",
})


def _state_names(cfg: dict) -> list[str]:
    """``observation.state`` column names from a robot config's arm/leg/hand widths."""
    return (
        [f"arm_{i}" for i in range(cfg["arm"])]
        + [f"leg_{i}" for i in range(cfg["leg"])]
        + [f"hand_{i}" for i in range(cfg["hand"])]
    )


# IMU components at fixed offsets in the 13-D vector (order matches _IMU_NAMES).
# A minority of h1 tasks (10/132, all "pick_and_place_*") ship only gyroscope+rpy --
# quaternion and accelerometer are empty [] -> a 6-D vector that breaks the static
# 13-D schema. Slot each present component into its canonical slice and zero-fill the
# absentees so the width is always 13 (faithful: unrecorded axes are 0, matching the
# AgiBot proprio missing-leaf zero-fill, rather than crashing or corrupting the schema).
_IMU_LAYOUT = (("quaternion", 4), ("accelerometer", 3), ("gyroscope", 3), ("rpy", 3))


def _imu_vec(imu: dict) -> np.ndarray:
    out = np.zeros(13, np.float32)
    off = 0
    for key, width in _IMU_LAYOUT:
        comp = np.asarray(imu.get(key) or [], np.float32).ravel()
        n = min(len(comp), width)
        out[off:off + n] = comp[:n]
        off += width
    return out


def _load_data_json(path: str) -> list:
    """Load an episode's data.json as a list of frame dicts, tolerating a truncated
    tail. A few episodes (e.g. compress_air_pumper_h1/episode_6) were written
    incompletely -- the top-level array ends mid-object. Recover every COMPLETE frame
    before the truncation (matching HF, which keeps such episodes minus the partial
    tail frame); return [] if nothing parses."""
    with open(path) as f:
        raw = f.read()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    i = raw.find("[")
    if i < 0:
        return []
    i += 1
    out: list = []
    n = len(raw)
    while i < n:
        while i < n and raw[i] in " \t\r\n,":
            i += 1
        if i >= n or raw[i] == "]":
            break
        try:
            obj, i = dec.raw_decode(raw, i)
        except json.JSONDecodeError:
            break  # hit the truncated tail object
        out.append(obj)
    return out


def _action_vec(frame: dict) -> np.ndarray:
    """Per-frame 14-D arm action from ``actions.sol_q`` (the IK joint solution,
    7 left + 7 right). Raise (rather than silently emit a different width) if it is
    absent, so a schema mismatch is caught loudly instead of corrupting episodes."""
    ac = frame["actions"]
    if "sol_q" not in ac:
        raise KeyError("HumanoidEveryday frame missing actions.sol_q (14-D arm action)")
    return np.asarray(ac["sol_q"], np.float32)


def _intrinsics(robot_type: str) -> np.ndarray:
    fx, fy, cx, cy = _INTRINSICS[robot_type]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


class HumanoidEverydayConverter(BaseConverter):
    name = "HumanoidEveryday"

    # Two robots = two state spaces; pick one via humanoideveryday_<g1|h1>.
    SUBSETS = _ROBOT_CONFIG

    def __init__(self) -> None:
        self._task_desc: dict | None = None

    @staticmethod
    def _raw_root_of(ref: str) -> str:
        # ref = <raw_root>/<Category>/<task>/episode_N  -> up 3 levels
        return os.path.dirname(os.path.dirname(os.path.dirname(ref)))

    def _task_descriptions(self, raw_root: str) -> dict:
        if self._task_desc is None:
            path = os.path.join(raw_root, "task_description_dict.json")
            self._task_desc = json.load(open(path)) if os.path.exists(path) else {}
        return self._task_desc

    def source_id(self, ref: str) -> str:
        """Provenance: the raw episode dir relative to the HumanoidEveryday root,
        e.g. ``"Kitchen/close_a_kettle_lid_g1/close_a_kettle_lid/episode_3"``."""
        return self._rel_source(ref)

    def discover(self, raw_root: str) -> list[str]:
        if not self.subset:
            raise SystemExit("humanoideveryday needs a robot subset: "
                             "humanoideveryday_g1 or humanoideveryday_h1")
        from concurrent.futures import ThreadPoolExecutor
        want_g1 = self.subset == "g1"

        def subdirs(d: str) -> list[str]:
            try:
                with os.scandir(d) as it:
                    return [x.path for x in it
                            if not x.name.startswith(".") and x.is_dir(follow_symlinks=False)]
            except (NotADirectoryError, FileNotFoundError, PermissionError):
                return []

        def scan(d: str, depth: int = 0) -> list[str]:
            """episode_* dirs under one task dir, across all three layout depths."""
            eps = []
            for k in subdirs(d):
                if os.path.basename(k).startswith("episode_"):
                    eps.append(k)
                elif depth < 2:
                    eps += scan(k, depth + 1)
            return eps

        def probe(e: str):
            """Per-episode raw probe (threaded; this is the NFS-bound bulk):
            color/ presence + a summary of data.json. Mirrors the original
            filter semantics exactly."""
            if not os.path.isdir(os.path.join(e, "color")):
                return None            # was: pre-filtered before task grouping
            try:
                d = _load_data_json(os.path.join(e, "data.json"))
            except Exception:
                return ("bad",)        # missing/unreadable data.json -> dropped
            if not d:
                return ("empty",)      # zero-frame episode (HF drops these)
            g1 = d[0].get("robot_type") == "g1"
            ok = not any(fr.get("states") is None or fr.get("actions") is None for fr in d)
            return ("ok", g1, ok)

        with ThreadPoolExecutor(max_workers=64) as ex:
            task_dirs = [t for kids in ex.map(subdirs, subdirs(raw_root)) for t in kids]
            eps = [e for sub in ex.map(scan, task_dirs) for e in sub]
            probes = dict(zip(eps, ex.map(probe, eps)))

        by_task: dict[str, list[str]] = {}
        for e in eps:
            by_task.setdefault(os.path.dirname(e), []).append(e)

        def keep(task_eps: list[str]) -> list[str]:
            """Episodes of ONE task kept for this subset, mirroring HF's inclusion:
            drop HF-curated-out tasks; classify the robot from the first NON-EMPTY
            episode (an empty first episode used to except -> silently drop the whole
            task, e.g. compress_a_small_air_pump_g1); and drop invalid episodes
            (empty data.json, or ANY frame with null states/actions -- HF excludes the
            whole episode, not just the frame)."""
            task_eps = sorted(task_eps)
            # taskname = dir right below the category (e.g. "close_a_kettle_lid").
            taskname = os.path.relpath(task_eps[0], raw_root).split(os.sep)[1]
            if taskname in _HF_EXCLUDED_TASKS:
                return []
            robot_g1 = None
            valid: list[str] = []
            for e in task_eps:
                p = probes[e]
                if p is None or p[0] in ("bad", "empty"):
                    continue
                _, g1, ok = p
                if robot_g1 is None:
                    robot_g1 = g1
                if not ok:
                    continue  # null sensor/action frame -> HF drops the whole episode
                valid.append(e)
            if robot_g1 is None or robot_g1 != want_g1:
                return []
            return valid

        kept = [e for task_eps in by_task.values() for e in keep(task_eps)]
        print(f"[humanoideveryday] subset={self.subset}: {len(kept)} episodes", flush=True)
        return sorted(kept)

    def dataset_info(self, refs: list[Any]) -> DatasetInfo:
        """STATIC schema from the selected robot's config -- no episode is read."""
        cfg = self.SUBSETS[self.subset]
        h, w = cfg["res"]
        state_names = _state_names(cfg)
        half = ACTION_DIM // 2
        action_names = (
            [f"left_arm_{i}" for i in range(half)]
            + [f"right_arm_{i}" for i in range(ACTION_DIM - half)]
        )
        features = {
            naming.image_key(CAM): video_feature(h, w),
            naming.intrinsics_key(CAM): intrinsics_feature(),
            naming.STATE: vector_feature(len(state_names), names=state_names),
            naming.ACTION: vector_feature(ACTION_DIM, names=action_names),
            "observation.imu": vector_feature(13, names=_IMU_NAMES),
            naming.ee_pose_key("left"): array_feature((4, 4)),
            naming.ee_pose_key("right"): array_feature((4, 4)),
            "observation.head_rmat": array_feature((3, 3)),
        }
        return DatasetInfo(fps=FPS, robot_type=cfg["robot_type"], features=features)

    def iter_frames(self, ref: Any) -> Iterator[dict]:
        data = _load_data_json(os.path.join(ref, "data.json"))
        if not data:  # zero-frame episode (discover filters these; guard anyway)
            return
        # robot_type field is "g1" for G1; null/absent for H1 (fixes the old
        # ``or "g1"`` that gave H1 episodes G1 intrinsics).
        robot_type = "G1" if data[0].get("robot_type") == "g1" else "H1"
        K = _intrinsics(robot_type)
        task_key = os.path.basename(os.path.dirname(ref))  # "<task>" (dir name)
        task = self._task_descriptions(self._raw_root_of(ref)).get(task_key, task_key.replace("_", " "))

        for fr in data:
            st, ac = fr["states"], fr["actions"]
            imu = st["imu"]
            state = np.concatenate([
                np.asarray(st["arm_state"], np.float32),
                np.asarray(st["leg_state"], np.float32),
                np.asarray(st["hand_state"], np.float32),
            ])
            imu_vec = _imu_vec(imu)
            yield {
                naming.image_key(CAM): read_rgb(os.path.join(ref, fr["image"])),
                naming.intrinsics_key(CAM): K,
                naming.STATE: state,
                naming.ACTION: _action_vec(fr),
                "observation.imu": imu_vec,
                naming.ee_pose_key("left"): np.asarray(ac["left_pose"], np.float32),
                naming.ee_pose_key("right"): np.asarray(ac["right_pose"], np.float32),
                "observation.head_rmat": np.asarray(ac["head_rmat"], np.float32),
                "task": task,
            }
