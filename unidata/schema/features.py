"""Helpers to build LeRobot v3 feature-spec dicts.

A feature spec is ``{"dtype": str, "shape": tuple, "names": list[str] | None}``.
LeRobot auto-adds ``timestamp``/``frame_index``/``episode_index``/``index``/
``task_index``/``task``, so converters never declare those.
"""
from __future__ import annotations

from typing import Mapping, Sequence


def _norm_names(names):
    """Normalize a ``names`` spec for an info.json feature.

    LeRobot stores ``names`` verbatim in info.json, and the official
    ``droid_1.0.1`` dataset uses a ``dict`` there (``{"axes": [...]}``). So we
    pass a mapping through unchanged (to document layout/convention) and only
    copy a plain sequence into a list.
    """
    if names is None:
        return None
    if isinstance(names, Mapping):
        return dict(names)
    return list(names)


def video_feature(height: int, width: int) -> dict:
    """RGB video stream; frames are passed as HxWx3 uint8 arrays."""
    return {
        "dtype": "video",
        "shape": (int(height), int(width), 3),
        "names": ["height", "width", "channels"],
    }


def vector_feature(dim: int, names: Sequence[str] | None = None) -> dict:
    """1-D float32 feature (state, action, gaze, ...)."""
    return {
        "dtype": "float32",
        "shape": (int(dim),),
        "names": _norm_names(names),
    }


def array_feature(shape: Sequence[int], names=None) -> dict:
    """N-D float32 feature (intrinsics 3x3, extrinsics 4x4, keypoints 21x3, ...).

    ``names`` may be a sequence or a mapping (the latter records layout/convention
    in info.json, e.g. for camera matrices)."""
    return {
        "dtype": "float32",
        "shape": tuple(int(s) for s in shape),
        "names": _norm_names(names),
    }


# Documented per-frame camera-calibration matrices. Every UniData converter that
# ships calibration uses the SAME convention (agibotworld / egoverse / egodex):
# intrinsics = 3x3 pinhole K,
# extrinsics = 4x4 camera-to-world. We record that convention in the info.json
# ``names`` field (stored verbatim by LeRobot) so downstream users can read the
# layout without consulting the converter source. The matrices are kept PER FRAME
# (LeRobot's row model) even when constant within an episode.
_INTRINSICS_NAMES = {
    "axes": ["row", "col"],
    "matrix": "pinhole camera intrinsics K, 3x3 row-major",
    "layout": "[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]",
}
_EXTRINSICS_NAMES = {
    "axes": ["row", "col"],
    "matrix": "camera-to-world extrinsics, 4x4 homogeneous row-major",
    "layout": "[[R (3x3), t (3x1)], [0, 0, 0, 1]] ; maps camera-frame points to world",
}


def intrinsics_feature() -> dict:
    """Per-frame 3x3 pinhole intrinsics K (convention documented in info.json names)."""
    return array_feature((3, 3), names=_INTRINSICS_NAMES)


def extrinsics_feature() -> dict:
    """Per-frame 4x4 camera-to-world extrinsics (convention documented in info.json names)."""
    return array_feature((4, 4), names=_EXTRINSICS_NAMES)


def index_feature() -> dict:
    """Per-frame int64 scalar index into a per-field annotation lookup table (the
    same idiom as LeRobot's ``task`` -> ``task_index`` + ``tasks.parquet``).
    Scalar (shape ()) to match LeRobot's own int bookkeeping columns; the per-frame
    value must be a 0-d ``np.array(idx, np.int64)``."""
    return {"dtype": "int64", "shape": (1,), "names": None}
