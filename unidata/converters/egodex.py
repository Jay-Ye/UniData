"""EgoDex -> LeRobot v3.

Raw layout::

    EgoDex/<split>/<task>/{N}.mp4 + {N}.hdf5     (one episode per pair)

Each ``.hdf5`` holds:
  - ``camera/intrinsic``        : (3,3) static intrinsics
  - ``transforms/<joint>``      : (N,4,4) per-joint world poses; ``transforms/camera``
                                  is the per-frame camera-to-world pose (extrinsics)
  - ``confidences/<joint>``     : (N,) tracking confidence -- ~6% of files lack the
                                  group entirely; those emit -1 ("confidence unknown")
                                  so downstream can tell them from genuinely-untracked
                                  joints (conf ~0, whose poses ARKit extrapolates)
  - root attr ``llm_description`` : natural-language task

The paired ``.mp4`` carries the egocentric RGB frames. This is human hand/body
tracking data (no robot action), so we emit observation features only.

Per-joint world poses are transformed into the CAMERA frame (via
``inv(transforms/camera)``, matching the egoverse converter) and emitted as
``(J, 7)`` = ``[x, y, z, qw, qx, qy, qz]`` (translation + wxyz quaternion), NOT
the raw ``4x4`` homogeneous world matrix: the matrix's constant ``[0,0,0,1]``
bottom row and SO(3)-constrained rotation block make per-element normalization
stats meaningless, and camera-frame pose + wxyz quaternion is the convention the
egoverse converter already uses for wrist/ee poses. The camera-to-world
``extrinsics`` are still stored per frame, so world poses stay recoverable
(``T_world = extrinsics @ T_cam``). ALL joints are kept (joint selection is a
training-side concern).
"""
from __future__ import annotations

import os
from glob import glob
from typing import Any, Iterator

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from unidata.converters.base import BaseConverter, DatasetInfo
from unidata.schema import naming
from unidata.schema.features import (
    array_feature,
    extrinsics_feature,
    intrinsics_feature,
    vector_feature,
    video_feature,
)

CAM = "ego"
FPS = 30
POSE = "observation.pose"
POSE_CONF = "observation.pose_confidence"


def _joint_names(h5: h5py.File) -> list[str]:
    """Body/hand joint names (everything in transforms/ except the camera)."""
    return [k for k in sorted(h5["transforms"].keys()) if k != "camera"]


def _read_K(h5: h5py.File) -> np.ndarray:
    """``camera/intrinsic`` as a standard row-major K. A handful of raw files
    (~60/338k, e.g. extra/basic_pick_place/1040.hdf5) store the matrix TRANSPOSED
    (cx/cy in the bottom row); detect via the bottom row and fix, otherwise the
    downsampler's row-wise rescale misses cx/cy."""
    K = np.asarray(h5["camera/intrinsic"], np.float32)
    if abs(K[2, 0]) > 1e-6 or abs(K[2, 1]) > 1e-6:
        K = np.ascontiguousarray(K.T)
    return K


# Per-dim names recorded in info.json so the column is self-describing (camera-frame
# xyz + wxyz quaternion, the same convention as the egoverse wrist/ee poses).
_POSE_AXIS_NAMES = ["x", "y", "z", "qw", "qx", "qy", "qz"]


def _pose_names(joints: list[str]) -> dict:
    return {
        "axes": ["joint", "pose"],
        "joint": list(joints),
        "pose": _POSE_AXIS_NAMES,
        "frame": "camera (world joints mapped through inv(camera-to-world extrinsics))",
    }


def _world_poses_to_cam7(mats: np.ndarray, cam_pose: np.ndarray) -> np.ndarray:
    """(N, J, 4, 4) world joint poses + (N, 4, 4) camera-to-world extrinsics ->
    (N, J, 7) camera-frame ``[x, y, z, qw, qx, qy, qz]`` (wxyz quaternion,
    matching the egoverse converter's pose convention)."""
    T_w2c = np.linalg.inv(cam_pose.astype(np.float64))                  # (N, 4, 4)
    cam = np.einsum("nab,njbc->njac", T_w2c, mats.astype(np.float64))   # (N, J, 4, 4)
    n, j = cam.shape[:2]
    quat_xyzw = Rotation.from_matrix(cam[..., :3, :3].reshape(-1, 3, 3)).as_quat().reshape(n, j, 4)
    return np.concatenate([cam[..., :3, 3], quat_xyzw[..., [3, 0, 1, 2]]],  # -> wxyz
                          axis=-1).astype(np.float32)                   # (N, J, 7)


class EgoDexConverter(BaseConverter):
    name = "EgoDex"

    def discover(self, raw_root: str) -> list[str]:
        return sorted(glob(os.path.join(raw_root, "*", "*", "*.hdf5")))

    def source_id(self, ref: str) -> str:
        """Provenance: the raw hdf5 relative to the EgoDex root,
        e.g. ``"part1/basic_pick_place/1040.hdf5"``."""
        return self._rel_source(ref)

    def dataset_info(self, refs: list[Any]) -> DatasetInfo:
        import cv2

        ref = refs[0]
        with h5py.File(ref, "r") as h5:
            joints = _joint_names(h5)
        cap = cv2.VideoCapture(ref[:-5] + ".mp4")
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()
        n = len(joints)
        features = {
            naming.image_key(CAM): video_feature(h, w),
            naming.intrinsics_key(CAM): intrinsics_feature(),
            naming.extrinsics_key(CAM): extrinsics_feature(),
            POSE: array_feature((n, 7), names=_pose_names(joints)),  # camera-frame xyz + wxyz quat
            POSE_CONF: vector_feature(n, names=joints),
        }
        return DatasetInfo(fps=FPS, robot_type="human", features=features)

    def iter_frames(self, ref: Any) -> Iterator[dict]:
        import cv2

        with h5py.File(ref, "r") as h5:
            joints = _joint_names(h5)
            K = _read_K(h5)
            cam_pose = np.asarray(h5["transforms/camera"], np.float32)  # (N,4,4)
            pose = _world_poses_to_cam7(
                np.stack([np.asarray(h5["transforms"][j], np.float32) for j in joints], axis=1),
                cam_pose,
            )  # (N,J,4,4) world -> (N,J,7) camera-frame
            cgrp = h5["confidences"] if "confidences" in h5 else None  # group is optional upstream
            conf = np.stack(
                [np.asarray(cgrp[j], np.float32) if (cgrp is not None and j in cgrp)
                 else np.full(pose.shape[0], -1.0, np.float32) for j in joints],
                axis=1,
            )  # (N,J); -1 = confidence unknown (missing upstream), NOT untracked
            task = h5.attrs.get("llm_description", h5.attrs.get("task", "egocentric manipulation"))
            task = task.item() if hasattr(task, "item") else str(task)

        n_frames = pose.shape[0]
        cap = cv2.VideoCapture(ref[:-5] + ".mp4")
        try:
            for i in range(n_frames):
                ok, bgr = cap.read()
                if not ok:
                    break
                yield {
                    naming.image_key(CAM): bgr[..., ::-1].copy(),  # BGR -> RGB
                    naming.intrinsics_key(CAM): K,
                    naming.extrinsics_key(CAM): cam_pose[i],
                    POSE: pose[i],
                    POSE_CONF: conf[i],
                    "task": task,
                }
        finally:
            cap.release()

    # ---- PASSTHROUGH mode -------------------------------------------------------
    # One episode = one {N}.mp4 + {N}.hdf5 pair; the mp4 is copied verbatim by
    # PassthroughV3Writer, so only the h5-derived rows are emitted here.

    def video_sources(self, ref: Any) -> dict[str, str]:
        return {naming.image_key(CAM): ref[:-5] + ".mp4"}

    def iter_rows(self, ref: Any, max_frames: int) -> Iterator[dict]:
        """Per-frame rows WITHOUT video decode: min(pose length, max_frames) rows,
        where ``max_frames`` is the probed video frame count (rows must never
        outnumber video frames)."""
        with h5py.File(ref, "r") as h5:
            joints = _joint_names(h5)
            K = _read_K(h5)
            cam_pose = np.asarray(h5["transforms/camera"], np.float32)
            pose = _world_poses_to_cam7(
                np.stack([np.asarray(h5["transforms"][j], np.float32) for j in joints], axis=1),
                cam_pose,
            )  # (N,J,4,4) world -> (N,J,7) camera-frame
            # "Most (but not all!)" EgoDex h5s have a confidences group (official
            # README) — ~6% legitimately lack it; fill -1 ("confidence unknown")
            # so downstream can tell those from genuinely-untracked (~0) joints.
            cgrp = h5["confidences"] if "confidences" in h5 else None
            conf = np.stack(
                [np.asarray(cgrp[j], np.float32) if (cgrp is not None and j in cgrp)
                 else np.full(pose.shape[0], -1.0, np.float32) for j in joints],
                axis=1,
            )
            task = h5.attrs.get("llm_description", h5.attrs.get("task", "egocentric manipulation"))
            task = task.item() if hasattr(task, "item") else str(task)

        n = min(pose.shape[0], max_frames)
        for i in range(n):
            yield {
                naming.intrinsics_key(CAM): K,
                naming.extrinsics_key(CAM): cam_pose[i],
                POSE: pose[i],
                POSE_CONF: conf[i],
                "task": task,
            }
