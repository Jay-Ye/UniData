"""AgiBotWorld Beta -> LeRobot v3 (Alpha is a subset of Beta). Raw-reading logic
ported from AnyData's ``anydata/converters/agibotworld.py`` + ``agibotworld_utils.py``
(re-implemented here; nothing is imported from anydata).

Beta ships end-effector variants with DIFFERENT proprio dims + camera sets; the
gripper and dexhand variants are supported here (the tactile tasks are skipped).
Each is a BaseConverter SUBSET, converted one at a time via the dataset key
``agibotworld_<gripper|dexhand>`` (``subset=None`` -> gripper, the upstream
default bucket). The variant is a deterministic function of ``task_id`` (see the
``_DEXHAND_TASK_IDS`` / ``_TACTILE_TASK_IDS`` lists). See ``_SUBSET_CAMS`` /
``_SUBSET_EFFECTOR`` for the per-variant camera set + effector.position width.

Raw layout (one ``task_id`` directory; many ``episode_id`` directories)::

    <root>/observations/<task_id>/<episode_id>/videos/<cam>_color.mp4
    <root>/observations/<task_id>/<episode_id>/depth/head_depth_NNNNNN.png   (DROPPED)
    <root>/proprio_stats/<task_id>/<episode_id>/proprio_stats.h5
    <root>/parameters/<task_id>/<episode_id>/parameters/camera/
        <cam>_intrinsic_params.json
        <cam>_extrinsic_params_aligned.json
    <root>/task_info/task_<task_id>.json

Cameras (``<cam>``) kept per variant: gripper = ``head`` + RGB ``hand_left`` /
``hand_right``; dexhand = ``head`` only (it ships no RGB wrist cams, and its wrist
fisheyes are dropped). All fisheyes and the sparse ``head_depth`` PNGs are dropped
everywhere.

``proprio_stats.h5`` holds ``/action`` and ``/state`` groups, each nested by
joint/link, e.g. ``/action/joint/position``, ``/action/effector/position``,
``/action/head/position``, ``/action/waist/position``, ``/action/robot/velocity``
and the parallel ``/state/...`` datasets. The action / state layout is DECLARED
explicitly (``_action_schema`` / ``_state_schema``, parametrized by the variant's
effector width: gripper 36/55-d, dexhand 46/65-d), not inferred from any episode,
so the schema is authoritative and static (no first-episode peek); each episode's
h5 leaves are flattened and slotted into that fixed layout.

``task_info/task_<task_id>.json`` is a list of episode dicts. The matching entry
(``episode_id``) provides ``task_name`` / ``init_scene_text`` and a list of
``label_info.action_config`` segments (each with ``start_frame`` / ``end_frame``
and optional ``action_text`` / ``skill``). A complete episode is NEVER split: one
source episode -> one output episode. ``task_name`` becomes the LeRobot ``task``;
``scene`` / ``subtask`` (= action_text) / ``skill`` are emitted as per-frame STRINGS
(``frame["scene"]=...``; frames outside every segment fall back to ""), declared via
``ANNOTATION_FIELDS``. The writer (LeRobotV3Writer) interns them once at finalize into
``<field>_index`` columns + ``meta/<field>.parquet`` lookup tables -- exactly like
lerobot's ``task``/``task_index``/``tasks.parquet`` -- and aggregate_shards.py
merges/remaps them across shards automatically.

Mapping (per frame):
  - RGB <cam> mp4        -> observation.images.<cam>      (HxWx3 uint8 RGB)
  - per-cam intrinsics   -> observation.intrinsics.<cam>  (3,3 float32, K only)
  - per-frame extrinsics -> observation.extrinsics.<cam>  (4,4 cam2world float32)
  - /action (flattened)  -> action                        (1-D float32 + names)
  - /state  (flattened)  -> observation.state             (1-D float32 + names)
  - task_name            -> "task"; scene/subtask/skill -> per-frame strings (writer interns)
"""
from __future__ import annotations

import json
import os
from glob import glob
from typing import Any, Iterator

import h5py
import numpy as np

from unidata.converters.base import BaseConverter, DatasetInfo
from unidata.schema import naming
from unidata.schema.features import (
    extrinsics_feature,
    intrinsics_feature,
    vector_feature,
    video_feature,
)

FPS = 30  # AgiBotWorld videos are 30 fps (metadata "framerate" of 10 is unrelated).
ROBOT_TYPE = "a2d"


# AgiBot World Beta ships end-effector variants with DIFFERENT proprio dims and
# camera sets (ported from any4lerobot's agibot_utils/config.py ``task_config``
# split). They CANNOT share one LeRobot schema, so each is a BaseConverter SUBSET
# (dataset key ``agibotworld_<gripper|dexhand>``); the variant is a deterministic
# function of ``task_id`` (id lists below, ``gripper`` is the default bucket --
# exactly like the upstream spreadsheet). Differences:
#   * gripper : effector.position 2-D  (parallel gripper), RGB wrist cams.
#   * dexhand : effector.position 12-D (6-DoF hand x2); ships NO RGB wrist cams, only
#               hand fisheyes, which are dropped -> head camera only.
#   * tactile : a gripper with 4 extra fingertip sensor streams; NOT converted, its
#               tasks are skipped.
# Fisheyes stay excluded across all variants (GOP-120 wide-angle the pipeline
# doesn't use; re-encoding blows them up ~16-20x). Task-id lists come from
# https://docs.google.com/spreadsheets/d/1GWMFHYo3UJADS7kkScoJ5ObbQfAFasPuaeC7TJUr1Cc
_DEXHAND_TASK_IDS = frozenset({
    "475", "536", "547", "548", "549", "554", "577", "578", "591", "595", "608",
    "620", "622", "660", "679", "705", "710", "727", "730", "731", "749", "753",
})
_TACTILE_TASK_IDS = frozenset({
    "666", "675", "676", "677", "694", "737", "774",
})

_SUBSET_CAMS = {
    "gripper": ("head", "hand_left", "hand_right"),
    "dexhand": ("head",),
}
# effector.position width per variant (drives action + state dims).
_SUBSET_EFFECTOR = {"gripper": 2, "dexhand": 12}


def _subset_for_task(task_id: str) -> str:
    """AgiBot Beta eef variant for a ``task_id`` (id lists; else gripper). ``tactile``
    is returned only so that those tasks match no supported subset and are skipped."""
    t = str(task_id)
    if t in _DEXHAND_TASK_IDS:
        return "dexhand"
    if t in _TACTILE_TASK_IDS:
        return "tactile"
    return "gripper"


def _cam_resolution(cam: str) -> tuple[int, int]:
    """AgiBot's released per-camera (height, width)."""
    return (768, 960) if cam.endswith("fisheye") else (480, 640)


# EXPLICIT per-frame proprio schema, parametrized by the per-variant effector width
# (``eff``: 2 gripper, 12 dexhand -- like any4lerobot's per-eef task_config).
# Each entry is ``(h5_leaf, width)`` IN _flatten_proprio's sorted-key order; declaring
# it makes the schema authoritative + static instead of inferred from episode 0 (which
# silently zero-fills/drops when an episode's fields differ). gripper: Action=36,
# State=55; dexhand: Action=46, State=65 (effector +10). Richer than the official
# lerobot2.0 script (which keeps only joint/effector/head/waist) -- we also keep
# end-effector Cartesian pose + robot odometry + the raw ``state/joint/current_value``
# motor currents. Conversion is FAITHFUL: every raw proprio leaf is preserved
# (current_value is amps, a different unit -- whether to feed it to a model / how to
# normalize it is a TRAINING decision, handled by the modality mapping on the training
# side, not by dropping data here).
def _action_schema(eff: int) -> list[tuple[str, int]]:
    return [
        ("effector/position", eff), ("end/orientation", 8), ("end/position", 6),
        ("head/position", 2), ("joint/position", 14), ("robot/velocity", 2),
        ("waist/position", 2),
    ]


def _state_schema(eff: int) -> list[tuple[str, int]]:
    return [
        ("effector/position", eff), ("end/orientation", 8), ("end/position", 6),
        ("head/position", 2),
        ("joint/current_value", 14), ("joint/position", 14),
        ("robot/orientation", 4), ("robot/position", 3), ("waist/position", 2),
    ]  # joint/current_value KEPT: faithful raw; training excludes it via modality


_LEAF_COMPONENTS = {
    "end/orientation": ["ee0_qx", "ee0_qy", "ee0_qz", "ee0_qw",
                        "ee1_qx", "ee1_qy", "ee1_qz", "ee1_qw"],
    "end/position":    ["ee0_x", "ee0_y", "ee0_z", "ee1_x", "ee1_y", "ee1_z"],
    "robot/orientation": ["qx", "qy", "qz", "qw"],
    "robot/position":    ["x", "y", "z"],
}


def _schema_names(schema: list[tuple[str, int]]) -> list[str]:
    names: list[str] = []
    for leaf, w in schema:
        comps = _LEAF_COMPONENTS.get(leaf) or [str(i) for i in range(w)]
        assert len(comps) == w, f"{leaf}: {len(comps)} labels != width {w}"
        names += [f"{leaf}/{c}" for c in comps]
    return names

# Intrinsics rescaling detection thresholds (ported from AnyData). Some AgiBot
# episode ranges ship intrinsics calibrated at a higher resolution than the
# released video; the principal point reveals which. ``< threshold`` => already
# rescaled (correct); otherwise we divide by the per-camera ratio below.
_RESCALED_THRESHOLDS = {
    "head": ("ppx", 400),
    "hand_left": ("ppx", 380),
    "hand_right": ("ppx", 380),
    "head_center_fisheye": ("pu", 600),
    "head_left_fisheye": ("pu", 600),
    "head_right_fisheye": ("pu", 600),
}


def _check_rescaled(intrinsics_raw: dict, cam: str) -> bool | None:
    """True if intrinsics already match the released video resolution."""
    info = _RESCALED_THRESHOLDS.get(cam)
    if info is None:
        return None
    pp_key, threshold = info
    if pp_key not in intrinsics_raw:
        return None
    return intrinsics_raw[pp_key] < threshold


def _intrinsics_K(intrinsics_path: str, cam: str) -> np.ndarray:
    """Read a 3x3 camera matrix K from AgiBot's intrinsic-params JSON.

    Keeps only the 3x3 K (distortion coefficients are dropped). Supports both
    ``plumb_bob`` (fx/fy/ppx/ppy) and ``equidistant``/fisheye (fu/fv/pu/pv)
    distortion models, and applies AnyData's resolution-rescaling heuristic.
    """
    with open(intrinsics_path) as f:
        intr = json.load(f)
    if "intrinsic" in intr:
        intr = intr["intrinsic"]
    model = intr.get("distortion_model", "plumb bob")

    x_ratio, y_ratio = 1.0, 1.0
    try:
        rescaled = _check_rescaled(intr, cam)
    except Exception:  # malformed intrinsics -> assume rescaled (no adjustment).
        rescaled = None

    if model == "plumb bob":
        if rescaled is False:
            if cam.startswith("head"):
                x_ratio, y_ratio = 2.0, 1.5
            elif cam.startswith("hand"):
                x_ratio, y_ratio = 1.325, 1.0
        fx, fy, cx, cy = intr["fx"], intr["fy"], intr["ppx"], intr["ppy"]
    elif model == "equidistant":
        if rescaled is False:
            x_ratio, y_ratio = 2.0, 2.0
        fx, fy, cx, cy = intr["fu"], intr["fv"], intr["pu"], intr["pv"]
    else:
        raise ValueError(f"invalid intrinsics model {model!r} for cam {cam}")

    return np.array(
        [
            [fx / x_ratio, 0.0, cx / x_ratio],
            [0.0, fy / y_ratio, cy / y_ratio],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _extrinsic_to_matrix(entry: dict) -> np.ndarray:
    """rotation_matrix (3x3) + translation_vector (3,) -> 4x4 cam2world."""
    ext = entry["extrinsic"] if "extrinsic" in entry else entry
    rot = np.asarray(ext["rotation_matrix"], dtype=np.float64)
    tvec = np.asarray(ext["translation_vector"], dtype=np.float64).reshape(3, 1)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = rot
    T[:3, 3] = tvec[:, 0]
    return T


def _h5_to_dict(node: Any) -> Any:
    """Recursively materialise an h5py group/dataset into nested numpy dicts."""
    if isinstance(node, h5py.Dataset):
        return node[:]
    return {k: _h5_to_dict(node[k]) for k in node.keys()}


def _flatten_proprio(group: dict) -> tuple[list[str], dict]:
    """Flatten a nested action/state dict into ordered (names, leaf-arrays).

    Returns a deterministic list of column names ``"<g1>/<g2>/.../i"`` and a
    parallel dict mapping each leaf path to its (T, D) array. Only per-frame
    leaves (ndim >= 2; a leading time axis plus >=1 feature axis) are kept, so
    scalar/static metadata datasets are ignored -- matching AnyData's
    ``len(val.shape) > 1`` filter.
    """
    names: list[str] = []
    leaves: dict[str, np.ndarray] = {}

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for key in sorted(node.keys()):
                child = f"{prefix}/{key}" if prefix else str(key)
                _walk(node[key], child)
        else:
            arr = np.asarray(node)
            if arr.ndim < 2:  # not per-frame (no feature axis) -> skip
                return
            flat = arr.reshape(arr.shape[0], -1).astype(np.float32)
            leaves[prefix] = flat
            for i in range(flat.shape[1]):
                names.append(f"{prefix}/{i}")

    _walk(group, "")
    return names, leaves


def _stack_proprio(leaves: dict, names: list[str], n_frames: int) -> np.ndarray:
    """Concatenate per-frame proprio leaves into a fixed (T, D) float32 array.

    ``names`` (from the first episode) defines column order/width. Leaves are
    truncated/padded to ``n_frames`` so a length mismatch never crashes.
    """
    cols: list[np.ndarray] = []
    by_leaf: dict[str, list[str]] = {}
    for nm in names:
        leaf = nm.rsplit("/", 1)[0]
        by_leaf.setdefault(leaf, []).append(nm)

    for leaf, leaf_names in by_leaf.items():
        width = len(leaf_names)
        arr = leaves.get(leaf)
        if arr is None:
            cols.append(np.zeros((n_frames, width), dtype=np.float32))
            continue
        if arr.shape[0] < n_frames:  # pad short streams with the last frame
            pad = np.repeat(arr[-1:], n_frames - arr.shape[0], axis=0)
            arr = np.concatenate([arr, pad], axis=0)
        else:
            arr = arr[:n_frames]
        if arr.shape[1] != width:  # width drift across episodes -> fit the schema
            fixed = np.zeros((n_frames, width), dtype=np.float32)
            k = min(width, arr.shape[1])
            fixed[:, :k] = arr[:, :k]
            arr = fixed
        cols.append(arr.astype(np.float32))

    if not cols:
        return np.zeros((n_frames, 0), dtype=np.float32)
    return np.concatenate(cols, axis=1)


def _read_task_info(raw_root: str, task_id: str, episode_id: str) -> dict | None:
    """Locate and parse the task_info entry for one episode."""
    path = os.path.join(raw_root, "task_info", f"task_{task_id}.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            entries = json.load(f)
    except Exception:
        return None
    for entry in entries:
        if str(entry.get("episode_id")) == str(episode_id):
            return entry
    return None


class _EpisodeRef:
    """One AgiBot episode segment (task_id / episode_id + frame range)."""

    def __init__(self, raw_root: str, task_id: str, episode_id: str, seg: dict) -> None:
        self.raw_root = raw_root
        self.task_id = task_id
        self.episode_id = episode_id
        self.seg = seg

    @property
    def obs_dir(self) -> str:
        return os.path.join(self.raw_root, "observations", self.task_id, self.episode_id)

    @property
    def param_dir(self) -> str:
        base = os.path.join(self.raw_root, "parameters", self.task_id, self.episode_id)
        nested = os.path.join(base, "parameters", "camera")  # documented full-release layout
        return nested if os.path.isdir(nested) else os.path.join(base, "camera")  # sample layout

    @property
    def proprio_path(self) -> str:
        return os.path.join(
            self.raw_root, "proprio_stats", self.task_id, self.episode_id, "proprio_stats.h5"
        )

    def video_path(self, cam: str) -> str:
        return os.path.join(self.obs_dir, "videos", f"{cam}_color.mp4")

    def __repr__(self) -> str:
        return f"AgiBot(task={self.task_id}, ep={self.episode_id}, " \
               f"frames={self.seg['start']}:{self.seg['end']})"


def _decode_rgb_range(path: str, start: int, end: int) -> Iterator[np.ndarray]:
    """Yield RGB (HxWx3 uint8) frames for absolute indices ``[start, end)``.

    Uses PyAV (bundled FFmpeg + libdav1d), because AgiBot videos are AV1-encoded
    and the system OpenCV/FFmpeg build cannot software-decode AV1. For segments
    that don't start at 0 we ``seek`` to the keyframe at/just before ``start`` and
    map each decoded frame back to its absolute index via PTS, so a late segment
    of a long video doesn't re-decode the whole file (essential at full scale).
    Falls back to decode-from-0 if PTS/rate are unavailable (frames still filtered
    by index, so the result is identical — just slower)."""
    import av

    try:
        container = av.open(path)
    except Exception:
        return
    try:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate
        tb = stream.time_base
        if start > 0 and rate and tb:
            try:  # seek to the keyframe at/just before `start`
                container.seek(int(start / float(rate) / float(tb)),
                               stream=stream, backward=True, any_frame=False)
            except Exception:
                pass
        counter = 0
        for frame in container.decode(video=0):
            # Prefer the PTS-derived absolute index (valid after a seek); fall back
            # to a running counter when PTS is missing (only correct from frame 0).
            if frame.pts is not None and rate and tb:
                idx = int(round(float(frame.pts) * float(tb) * float(rate)))
            else:
                idx = counter
            counter += 1
            if idx < start:
                continue
            if idx >= end:
                break
            yield frame.to_ndarray(format="rgb24")
    finally:
        container.close()


class AgiBotWorldConverter(BaseConverter):
    name = "AgiBotWorld"

    # Each end-effector variant has its own schema; pick one via
    # ``agibotworld_<gripper|dexhand>``. ``subset=None`` defaults to gripper
    SUBSETS = _SUBSET_CAMS

    _DEFAULT_TASK = "Perform the task"

    def _active_subset(self) -> str:
        """Parent-side variant: the selected subset, or gripper (the default bucket)."""
        return self.subset or "gripper"

    @staticmethod
    def _spec(subset: str) -> tuple[tuple[str, ...], list[str], list[str]]:
        eff = _SUBSET_EFFECTOR[subset]
        return (
            _SUBSET_CAMS[subset],
            _schema_names(_action_schema(eff)),
            _schema_names(_state_schema(eff)),
        )

    @staticmethod
    def _dataset_roots(raw_root: str) -> list[str]:
        """Resolve the actual AgiBot root(s) under ``raw_root``.

        Supports both the documented single-root layout (``raw_root`` itself has
        an ``observations/`` dir -- the canonical ``AgiBotWorld-Beta/``) and the
        released per-split nesting where ``raw_root`` is a parent of many
        ``AgiBotWorld-<Alpha|Beta>-<NNN>/`` dirs, each a self-contained root
        (``observations/``, ``proprio_stats/``, ``parameters/``, ``task_info/``
        live inside it)."""
        if os.path.isdir(os.path.join(raw_root, "observations")):
            return [raw_root]
        subs = sorted(glob(os.path.join(raw_root, "AgiBotWorld-*", "observations")))
        return [os.path.dirname(s) for s in subs]

    def discover(self, raw_root: str) -> list[_EpisodeRef]:
        """Episodes whose ``task_id`` belongs to the active eef variant (the subsets
        are disjoint task-id groups, so one output dataset = one homogeneous schema)."""
        want = self._active_subset()
        refs: list[_EpisodeRef] = []
        for root in self._dataset_roots(raw_root):
            for ep_dir in sorted(glob(os.path.join(root, "observations", "*", "*"))):
                if not os.path.isdir(os.path.join(ep_dir, "videos")):
                    continue
                episode_id = os.path.basename(ep_dir)
                task_id = os.path.basename(os.path.dirname(ep_dir))
                if _subset_for_task(task_id) != want:
                    continue
                refs.append(_EpisodeRef(root, task_id, episode_id,
                                        {"start": 0, "end": None}))
        print(f"[agibotworld] subset={want}: {len(refs)} episodes", flush=True)
        return refs

    # ---- per-frame annotations: task string + scene/subtask/skill strings ----
    # Emitted per frame as plain strings (parallel to ``task``); the writer interns
    # them into ``<field>_index`` columns + ``meta/<field>.parquet`` at finalize
    # (subtask = the per-segment action description, lerobot's standard sub-task slot).
    ANNOTATION_FIELDS = ("scene", "subtask", "skill")

    def source_id(self, ref: "_EpisodeRef") -> str:
        """Provenance: the episode's raw dir relative to the AgiBot root
        (``observations/<task_id>/<episode_id>`` et al. share this stem)."""
        return f"{ref.task_id}/{ref.episode_id}"

    def _frame_annotations(self, ref: "_EpisodeRef", n_frames: int):
        """Return ``(task_name, ann)`` where ``ann`` maps each ANNOTATION_FIELDS name
        to a per-frame ``(n_frames,)`` object array of strings. ``subtask``/``skill``
        come from the covering ``action_config`` segment; frames outside every segment
        fall back to ``""``. Sets ``self.last_coverage`` (fraction of covered frames)."""
        te = _read_task_info(ref.raw_root, ref.task_id, ref.episode_id)
        task_name = (te or {}).get("task_name") or self._DEFAULT_TASK
        scene = (te or {}).get("init_scene_text") or ""
        subtask = np.full(n_frames, "", dtype=object)
        skill = np.full(n_frames, "", dtype=object)
        covered = np.zeros(n_frames, bool)
        if te is not None:
            for seg in (te.get("label_info") or {}).get("action_config") or []:
                s, e = max(0, int(seg.get("start_frame", 0))), min(n_frames, int(seg.get("end_frame", n_frames)))
                if e > s:
                    subtask[s:e] = seg.get("action_text") or ""
                    skill[s:e] = seg.get("skill") or ""
                    covered[s:e] = True
        self.last_coverage = float(covered.mean()) if n_frames else 0.0
        ann = {"scene": np.full(n_frames, scene, dtype=object),
               "subtask": subtask, "skill": skill}
        return task_name, ann

    @staticmethod
    def _frame_count(ep_dir: str) -> int:
        try:
            import cv2

            cap = cv2.VideoCapture(os.path.join(ep_dir, "videos", "head_color.mp4"))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            return max(n, 0)
        except Exception:
            return 0

    def dataset_info(self, refs: list[Any]) -> DatasetInfo:
        cams, action_names, state_names = self._spec(self._active_subset())
        features: dict = {}
        for cam in cams:
            h, w = _cam_resolution(cam)
            features[naming.image_key(cam)] = video_feature(h, w)
            features[naming.intrinsics_key(cam)] = intrinsics_feature()
            features[naming.extrinsics_key(cam)] = extrinsics_feature()

        features[naming.ACTION] = vector_feature(len(action_names), names=action_names)
        features[naming.STATE] = vector_feature(len(state_names), names=state_names)
        return DatasetInfo(fps=FPS, robot_type=ROBOT_TYPE, features=features)

    def iter_frames(self, ref: Any) -> Iterator[dict]:
        """Whole episode (decode every frame). Per-frame language = task_name +
        scene/action_text/skill indices; the episode is never split by segment.
        Cams/schema are derived from ``ref.task_id`` (the worker never set_subset)."""
        cams, action_names, state_names = self._spec(_subset_for_task(ref.task_id))

        n_frames = self._frame_count(ref.obs_dir)
        if n_frames <= 0:
            return
        task_name, ann = self._frame_annotations(ref, n_frames)

        # Per-camera static intrinsics + per-frame extrinsics (Beta: parameters/
        # <task>/<ep>/parameters/camera/<cam>_{intrinsic,extrinsic_aligned}.json).
        intrinsics: dict[str, np.ndarray | None] = {}
        extrinsics: dict[str, list | dict | None] = {}
        for cam in cams:
            intrinsics[cam] = self._safe_intrinsics(ref, cam)
            extrinsics[cam] = self._safe_extrinsics(ref, cam)

        action_seg, state_seg = self._segment_proprio(ref, action_names, state_names, 0, n_frames)

        # Decode each camera's AV1 stream over the whole episode (PyAV/libdav1d).
        gens = {cam: _decode_rgb_range(ref.video_path(cam), 0, n_frames) for cam in cams}
        # image + intrinsics + extrinsics keys expected per frame.
        n_obs_keys = 3 * len(cams)

        try:
            for i in range(n_frames):
                frame: dict = {}
                short = False
                for cam in cams:
                    rgb = next(gens[cam], None)
                    if rgb is None:
                        short = True  # stream exhausted -> stop this frame
                        break
                    frame[naming.image_key(cam)] = rgb
                    K = intrinsics[cam]
                    frame[naming.intrinsics_key(cam)] = (
                        K if K is not None else np.eye(3, dtype=np.float32)
                    )
                    frame[naming.extrinsics_key(cam)] = self._extrinsic_at(extrinsics[cam], i)
                if short or len(frame) < n_obs_keys:
                    break  # a camera ran short -> truncate the episode cleanly
                frame[naming.ACTION] = action_seg[i]
                frame[naming.STATE] = state_seg[i]
                frame["task"] = task_name
                for f in self.ANNOTATION_FIELDS:
                    frame[f] = ann[f][i]
                yield frame
        finally:
            for g in gens.values():
                g.close()

    # ---- guarded per-camera calibration helpers -------------------------------

    def _safe_intrinsics(self, ref: _EpisodeRef, cam: str) -> np.ndarray | None:
        path = os.path.join(ref.param_dir, f"{cam}_intrinsic_params.json")
        try:
            if os.path.exists(path):
                return _intrinsics_K(path, cam)
        except Exception:  # malformed calibration -> identity fallback in iter
            pass
        return None

    def _safe_extrinsics(self, ref: _EpisodeRef, cam: str) -> list | dict | None:
        # "_aligned" is the full-release name; the sample ships plain "_extrinsic_params".
        for fn in (f"{cam}_extrinsic_params_aligned.json", f"{cam}_extrinsic_params.json"):
            path = os.path.join(ref.param_dir, fn)
            try:
                if os.path.exists(path):
                    with open(path) as f:
                        return json.load(f)
            except Exception:  # missing/corrupt extrinsics -> identity fallback
                pass
        return None

    @staticmethod
    def _extrinsic_at(extrinsics_all: list | dict | None, idx: int) -> np.ndarray:
        if extrinsics_all is None:
            return np.eye(4, dtype=np.float32)
        try:
            # A single static extrinsic (dict) applies to every frame; a list is
            # per-frame and indexed by frame.
            if isinstance(extrinsics_all, dict):
                return _extrinsic_to_matrix(extrinsics_all)
            if idx >= len(extrinsics_all):
                return np.eye(4, dtype=np.float32)
            return _extrinsic_to_matrix(extrinsics_all[idx])
        except Exception:
            return np.eye(4, dtype=np.float32)

    # ---- guarded proprio reading ----------------------------------------------

    def _segment_proprio(
        self, ref: _EpisodeRef, action_names: list[str], state_names: list[str],
        start: int, end: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = end - start
        try:
            with h5py.File(ref.proprio_path, "r") as f:
                action = _h5_to_dict(f["action"]) if "action" in f else {}
                state = _h5_to_dict(f["state"]) if "state" in f else {}
            _, action_leaves = _flatten_proprio(action)
            _, state_leaves = _flatten_proprio(state)
            # Slice each leaf to the segment frame range before stacking.
            action_leaves = self._slice_leaves(action_leaves, start, end)
            state_leaves = self._slice_leaves(state_leaves, start, end)
            action_seg = _stack_proprio(action_leaves, action_names, n)
            state_seg = _stack_proprio(state_leaves, state_names, n)
        except Exception:  # missing/corrupt proprio -> zero vectors (fixed width)
            action_seg = np.zeros((n, len(action_names)), dtype=np.float32)
            state_seg = np.zeros((n, len(state_names)), dtype=np.float32)
        return action_seg, state_seg

    @staticmethod
    def _slice_leaves(leaves: dict, start: int, end: int) -> dict:
        out = {}
        for leaf, arr in leaves.items():
            lo = min(start, arr.shape[0])
            hi = min(end, arr.shape[0])
            out[leaf] = arr[lo:hi] if hi > lo else arr[:0]
        return out

    # ---- whole-episode PASSTHROUGH mode ----------------------------------------
    # One output episode per SOURCE episode; videos are never decoded (the source
    # mp4s are copied by PassthroughV3Writer). The action_config segments survive
    # as PER-FRAME task strings (LeRobot v3 stores task_index per frame), so no
    # language information is lost -- only episode boundaries change.

    def video_sources(self, ref: _EpisodeRef) -> dict[str, str]:
        # variant cams from ref.task_id (static per episode; every declared camera
        # is copied verbatim).
        cams, _, _ = self._spec(_subset_for_task(ref.task_id))
        return {naming.image_key(cam): ref.video_path(cam) for cam in cams}

    def iter_rows(self, ref: _EpisodeRef, n_frames: int) -> Iterator[dict]:
        """Per-frame rows WITHOUT video decode, exactly ``n_frames`` of them (copy
        lane). ``n_frames`` must be <= every camera's frame count (the caller probes
        the containers). Per-frame language = task_name + scene/subtask/skill strings,
        identical to iter_frames (the only difference is no image decode). Cams/schema
        are derived from ``ref.task_id`` (the worker never set_subset)."""
        cams, action_names, state_names = self._spec(_subset_for_task(ref.task_id))

        task_name, ann = self._frame_annotations(ref, n_frames)

        intrinsics: dict[str, np.ndarray | None] = {}
        extrinsics: dict[str, list | dict | None] = {}
        for cam in cams:
            intrinsics[cam] = self._safe_intrinsics(ref, cam)
            extrinsics[cam] = self._safe_extrinsics(ref, cam)

        action_seg, state_seg = self._segment_proprio(
            ref, action_names, state_names, 0, n_frames
        )

        for i in range(n_frames):
            row: dict = {}
            for cam in cams:
                K = intrinsics[cam]
                row[naming.intrinsics_key(cam)] = (
                    K if K is not None else np.eye(3, dtype=np.float32)
                )
                row[naming.extrinsics_key(cam)] = self._extrinsic_at(extrinsics[cam], i)
            row[naming.ACTION] = action_seg[i]
            row[naming.STATE] = state_seg[i]
            row["task"] = task_name
            for f in self.ANNOTATION_FIELDS:
                row[f] = ann[f][i]
            yield row
