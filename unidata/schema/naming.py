"""Canonical LeRobot v3 feature naming for unidata.

Keys are kept consistent across datasets so converted datasets can be mixed
later. Per-dataset feature *dimensions* differ; the *keys* do not.
"""
from __future__ import annotations

# Flat policy vectors.
STATE = "observation.state"
ACTION = "action"

# Egocentric / human-body scalars.
EYE_GAZE = "observation.eye_gaze"
HEAD_POSE = "observation.head_pose"


def image_key(cam: str) -> str:
    return f"observation.images.{cam}"


def intrinsics_key(cam: str) -> str:
    return f"observation.intrinsics.{cam}"


def extrinsics_key(cam: str) -> str:
    return f"observation.extrinsics.{cam}"


def hand_keypoints_key(side: str) -> str:
    return f"observation.hand_keypoints.{side}"


def wrist_pose_key(side: str) -> str:
    return f"observation.wrist_pose.{side}"


def ee_pose_key(side: str) -> str:
    return f"observation.ee_pose.{side}"
