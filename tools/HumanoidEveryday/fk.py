"""Fingertip / wrist forward kinematics for HumanoidEveryday (G1 & H1).

Faithful port of psi's ``scripts/data/raw_he_to_psi0.py`` FK: the released
HumanoidEveryday data carries only joint *angles* (``actions.left_angles`` /
``right_angles``) + the arm IK solution (``actions.sol_q``) — NOT fingertip
positions. psi synthesises the fingertip xyz via pinocchio forward kinematics on
the Unitree G1 / H1(+inspire) URDF, reading named tip link-frames. This module
reproduces that exactly so the converted LeRobot-v3 dataset can carry the
psi-style 48-D hand-keypoint action space (same as egodex / egoverse).

Per hand we emit, in the robot **base (pelvis) frame** (pinocchio's URDF root —
psi's HE transform builds deltas in this frame; it never goes to camera frame):
  - wrist_pose  (7,)  : xyz(3) + quat wxyz(4)   [FK ``*_wrist_yaw_link`` + offset]
  - keypoints   (5,3) : [thumb, index, middle, ring, little] fingertip xyz

The G1 URDF exposes only 3 tip link-frames (thumb/index/middle); ring & little
are filled with the ``IGNORE`` (-1000) sentinel (egoverse/UniData convention for
structurally-missing per-hand data). H1 exposes all 5.

FK input widths (from ``actions``): G1 = left_angles(7)+right_angles(7)+sol_q(14)
= 28; H1 = convert_h1_hand(left 12->6)+convert_h1_hand(right 12->6)+sol_q(14) = 26.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

# Missing/masked per-hand sentinel — matches unidata/converters/egoverse.py and
# scripts/compute_norm_stats.py IGNORE (so those dims are dropped from norm stats).
IGNORE = np.float32(-1000.0)

# Fingertip output order for the (5,3) keypoints column.
TIP_ORDER = ("thumb", "index", "middle", "ring", "little")

# ---------------------------------------------------------------------------
# G1 constants (ported verbatim from psi raw_he_to_psi0.py)
# ---------------------------------------------------------------------------
LEFT_HAND_JOINTS_G1 = [
    "left_hand_thumb_0_joint", "left_hand_thumb_1_joint", "left_hand_thumb_2_joint",
    "left_hand_middle_0_joint", "left_hand_middle_1_joint",
    "left_hand_index_0_joint", "left_hand_index_1_joint",
]
RIGHT_HAND_JOINTS_G1 = [
    "right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
    "right_hand_index_0_joint", "right_hand_index_1_joint",
    "right_hand_middle_0_joint", "right_hand_middle_1_joint",
]
LEFT_ARM_JOINTS_G1 = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]
RIGHT_ARM_JOINTS_G1 = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
WRIST_FRAMES_G1 = {"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"}
HAND_FRAMES_G1 = {
    "left_thumb": "left_hand_thumb_2_link", "left_index": "left_hand_index_1_link",
    "left_middle": "left_hand_middle_1_link",
    "right_thumb": "right_hand_thumb_2_link", "right_index": "right_hand_index_1_link",
    "right_middle": "right_hand_middle_1_link",
}
OFFSETS_G1 = {
    "left_thumb": np.array([0.0, -0.0458, 0.0]), "left_index": np.array([0.0458, 0.0, 0.0]),
    "left_middle": np.array([0.0458, 0.0, 0.0]),
    "right_thumb": np.array([0.0, 0.0458, 0.0]), "right_index": np.array([0.0458, 0.0, 0.0]),
    "right_middle": np.array([0.0458, 0.0, 0.0]),
    "left_wrist": np.array([0.05, 0.0, 0.0]), "right_wrist": np.array([0.05, 0.0, 0.0]),
}

# ---------------------------------------------------------------------------
# H1 (+ inspire hand) constants
# ---------------------------------------------------------------------------
LEFT_HAND_JOINTS_H1 = [
    "L_pinky_proximal_joint", "L_ring_proximal_joint", "L_middle_proximal_joint",
    "L_index_proximal_joint", "L_thumb_proximal_pitch_joint", "L_thumb_proximal_yaw_joint",
]
RIGHT_HAND_JOINTS_H1 = [
    "R_pinky_proximal_joint", "R_ring_proximal_joint", "R_middle_proximal_joint",
    "R_index_proximal_joint", "R_thumb_proximal_pitch_joint", "R_thumb_proximal_yaw_joint",
]
LEFT_ARM_JOINTS_H1 = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_pitch_joint", "left_elbow_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]
RIGHT_ARM_JOINTS_H1 = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_pitch_joint", "right_elbow_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
MIMIC_JOINTS_H1 = [
    ("L_thumb_intermediate_joint", "L_thumb_proximal_pitch_joint", 1.6, 0.0),
    ("L_thumb_distal_joint", "L_thumb_proximal_pitch_joint", 2.4, 0.0),
    ("L_index_intermediate_joint", "L_index_proximal_joint", 1.0, 0.0),
    ("L_middle_intermediate_joint", "L_middle_proximal_joint", 1.0, 0.0),
    ("L_ring_intermediate_joint", "L_ring_proximal_joint", 1.0, 0.0),
    ("L_pinky_intermediate_joint", "L_pinky_proximal_joint", 1.0, 0.0),
    ("R_thumb_intermediate_joint", "R_thumb_proximal_pitch_joint", 1.6, 0.0),
    ("R_thumb_distal_joint", "R_thumb_proximal_pitch_joint", 2.4, 0.0),
    ("R_index_intermediate_joint", "R_index_proximal_joint", 1.0, 0.0),
    ("R_middle_intermediate_joint", "R_middle_proximal_joint", 1.0, 0.0),
    ("R_ring_intermediate_joint", "R_ring_proximal_joint", 1.0, 0.0),
    ("R_pinky_intermediate_joint", "R_pinky_proximal_joint", 1.0, 0.0),
]
WRIST_FRAMES_H1 = {"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"}
HAND_FRAMES_H1 = {
    "left_thumb": "L_thumb_tip", "left_index": "L_index_tip", "left_middle": "L_middle_tip",
    "left_ring": "L_ring_tip", "left_little": "L_pinky_tip",
    "right_thumb": "R_thumb_tip", "right_index": "R_index_tip", "right_middle": "R_middle_tip",
    "right_ring": "R_ring_tip", "right_little": "R_pinky_tip",
}


def convert_h1_hand(qpos: List[float]) -> List[float]:
    """Map a raw 12-D inspire-hand angle vector to the 6 URDF proximal joints
    (order: pinky, ring, middle, index, thumb_pitch, thumb_yaw). Ported verbatim."""
    out = [1.7 - qpos[i] for i in [4, 6, 2, 0]]
    out.append(1.2 - qpos[8])
    out.append(0.5 - qpos[9])
    return [float(x) for x in out]


def extract_action_joints(frame: Dict[str, Any], robot_type: str) -> np.ndarray:
    """Raw ``actions`` -> the 28-D (g1) / 26-D (h1) [hands..., arms(14)] vector FK consumes."""
    actions = frame.get("actions", {}) or {}
    r, l = actions.get("right_angles"), actions.get("left_angles")
    if r is None or l is None:
        raise ValueError("Missing left/right hand angles in actions.")
    hand_joints: List[float] = []
    if robot_type == "h1" and len(r) == 12 and len(l) == 12:
        hand_joints.extend(convert_h1_hand(l))
        hand_joints.extend(convert_h1_hand(r))
    else:
        hand_joints.extend(float(x) for x in l)
        hand_joints.extend(float(x) for x in r)
    sq = actions.get("sol_q")
    if sq is None:
        raise ValueError("Missing sol_q in actions.")
    arm_joints = [float(x) for x in sq]
    if len(arm_joints) != 14:
        raise ValueError(f"Expected sol_q to be 14D, got {len(arm_joints)}")
    action = np.array(hand_joints + arm_joints, dtype=np.float32)
    expected = 28 if robot_type == "g1" else 26
    if action.size != expected:
        raise ValueError(f"Expected {expected}D action for {robot_type}, got {action.size}")
    return action


def _joint_cfg_g1(action: np.ndarray) -> Dict[str, float]:
    a = np.asarray(action).reshape(-1)
    cfg: Dict[str, float] = {}
    cfg.update(zip(LEFT_HAND_JOINTS_G1, a[0:7]))
    cfg.update(zip(RIGHT_HAND_JOINTS_G1, a[7:14]))
    cfg.update(zip(LEFT_ARM_JOINTS_G1, a[14:21]))
    cfg.update(zip(RIGHT_ARM_JOINTS_G1, a[21:28]))
    return cfg


def _joint_cfg_h1(action: np.ndarray) -> Dict[str, float]:
    a = np.asarray(action).reshape(-1)
    cfg: Dict[str, float] = {}
    cfg.update(zip(LEFT_HAND_JOINTS_H1, a[0:6]))
    cfg.update(zip(RIGHT_HAND_JOINTS_H1, a[6:12]))
    cfg.update(zip(LEFT_ARM_JOINTS_H1, a[12:19]))
    cfg.update(zip(RIGHT_ARM_JOINTS_H1, a[19:26]))
    for target, source, mult, off in MIMIC_JOINTS_H1:
        if source in cfg:
            cfg[target] = cfg[source] * mult + off
    return cfg


def _joints_to_q(model: pin.Model, joint_dict: Dict[str, float]) -> np.ndarray:
    q = pin.neutral(model)
    for name, val in joint_dict.items():
        jid = model.getJointId(name)
        if jid == 0:  # joint not in model
            continue
        j = model.joints[jid]
        if j.nq == 1:
            q[j.idx_q] = float(val)
    return q


def _matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    x, y, z, w = Rotation.from_matrix(R).as_quat()  # scipy returns xyzw
    return np.array([w, x, y, z], dtype=np.float32)


@lru_cache(maxsize=4)
def _load_model(urdf_path: str) -> pin.Model:
    # Model-only build: kinematic tree + inertials, no mesh geometry loaded.
    return pin.buildModelFromUrdf(urdf_path)


class HandFK:
    """Per-robot FK: raw frame -> base-frame wrist_pose(7) + keypoints(5,3) per hand.

    forwardKinematics is run ONCE per frame; each link placement is then read from
    ``data.oMf`` (frame ids are resolved once in __init__)."""

    def __init__(self, robot_type: str, urdf_path: str):
        rt = robot_type.lower()
        if rt not in ("g1", "h1"):
            raise ValueError(f"robot_type must be g1|h1, got {robot_type!r}")
        self.robot_type = rt
        self.model = _load_model(urdf_path)
        self.data = self.model.createData()
        self._wrist_frames = WRIST_FRAMES_G1 if rt == "g1" else WRIST_FRAMES_H1
        self._hand_frames = HAND_FRAMES_G1 if rt == "g1" else HAND_FRAMES_H1
        self._offsets = OFFSETS_G1 if rt == "g1" else None
        self._joint_cfg = _joint_cfg_g1 if rt == "g1" else _joint_cfg_h1
        # Resolve + validate every link frame id once.
        self._fid = {name: self.model.getFrameId(name)
                     for name in set(self._wrist_frames.values()) | set(self._hand_frames.values())}
        nf = len(self.data.oMf)
        for name, fid in self._fid.items():
            if fid >= nf:
                raise RuntimeError(f"Frame {name} id={fid} >= nframes={nf}")

    def _read(self, frame_name: str, offset: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        oMf = self.data.oMf[self._fid[frame_name]]
        pos = np.asarray(oMf.translation, dtype=np.float64)
        if offset is not None:
            pos = pos + oMf.rotation @ offset.astype(np.float64)
        return pos.astype(np.float32), np.asarray(oMf.rotation, dtype=np.float32)

    def frame(self, raw_frame: Dict[str, Any]) -> Dict[str, np.ndarray]:
        action = extract_action_joints(raw_frame, self.robot_type)
        q = _joints_to_q(self.model, self._joint_cfg(action))
        pin.forwardKinematics(self.model, self.data, q)   # once per frame
        pin.updateFramePlacements(self.model, self.data)

        offsets = self._offsets
        out: Dict[str, np.ndarray] = {}
        for side in ("left", "right"):
            wxyz_off = offsets[f"{side}_wrist"] if offsets is not None else None
            wpos, wrot = self._read(self._wrist_frames[side], wxyz_off)
            out[f"wrist_pose_{side}"] = np.concatenate([wpos, _matrix_to_quat_wxyz(wrot)]).astype(np.float32)

            tips = np.full((5, 3), IGNORE, dtype=np.float32)
            for ti, tip in enumerate(TIP_ORDER):
                key = f"{side}_{tip}"
                if key in self._hand_frames:
                    toff = offsets[key] if (offsets is not None and key in offsets) else None
                    tips[ti], _ = self._read(self._hand_frames[key], toff)
            out[f"keypoints_{side}"] = tips
        return out
