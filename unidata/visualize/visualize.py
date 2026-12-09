"""One entry point to visualize any converted UniData LeRobot v3 dataset.

    python unidata/visualize/visualize.py <DatasetName> [--episode N [N ...]]
                                          [--num-episodes K] [--seed S] [--max-frames M]
                                          [--out DIR] [--source S] [--root BASE]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root for `unidata`
from unidata.schema import naming
from unidata.visualize.reader import LiteEpisode
from unidata.visualize.viz_utils import (
    draw_gaze_arrow, draw_points, draw_pose_axes, draw_skeleton, draw_skeleton_indexed,
    draw_text_panel, font_scale, paste_inset, points_to_camera_frame, project_to_image,
    put_text, quat_wxyz_to_R, write_video,
)

# Per-frame annotation strings overlaid in the bottom panel, in order (label, field).
ANNOTATION_FIELDS = [("task", "task"), ("name", "task_name"),
                     ("subtask", "subtask"), ("scene", "scene")]

IGNORE = -1000.0
_IGNORE_TOL = 0.5

# RGB colors
_GREEN, _CYAN, _RED, _ORANGE = (0, 230, 0), (0, 200, 255), (255, 60, 60), (255, 160, 0)

# MediaPipe 21-landmark topology (EgoVerse mecka/scale): wrist=0, then a 4-joint
# chain per finger rooted at the wrist. thumb 1-4, index 5-8, middle 9-12,
# ring 13-16, pinky 17-20.
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (0, 9), (9, 10), (10, 11), (11, 12),   # middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # pinky
]

# Project Aria MPS 21-landmark order (EgoVerse aria) — DIFFERENT from MediaPipe:
# fingertips 0-4 (thumb..pinky), wrist 5, thumb 6-7, index 8-10, middle 11-13,
# ring 14-16, pinky 17-19, palm-center 20 (drawn as a dot, no bone). Validated
# from the data itself: keypoint 5 coincides with wrist_pose (0.0 cm) and the
# minimum-spanning-tree of mean inter-keypoint distances reproduces exactly these
# chains (2-3.5 cm bones).
ARIA_HAND_EDGES = [
    (5, 6), (6, 7), (7, 0),                 # thumb
    (5, 8), (8, 9), (9, 10), (10, 1),       # index
    (5, 11), (11, 12), (12, 13), (13, 2),   # middle
    (5, 14), (14, 15), (15, 16), (16, 3),   # ring
    (5, 17), (17, 18), (18, 19), (19, 4),   # pinky
]


def _kp(side, color, edges=HAND_EDGES):
    return {"key": naming.hand_keypoints_key(side), "kind": "skeleton", "shape": (21, 3),
            "edges": edges, "color": color, "dot": 3, "label": f"{side[0].upper()}-hand"}


# EgoDex (Apple ARKit) 68-joint order = the converter's sorted transforms/ keys, so
# observation.pose row i is EGODEX_JOINTS[i]. Used to build per-side hand skeletons.
EGODEX_JOINTS = [
    "hip", "leftArm", "leftForearm", "leftHand", "leftIndexFingerIntermediateBase",
    "leftIndexFingerIntermediateTip", "leftIndexFingerKnuckle", "leftIndexFingerMetacarpal",
    "leftIndexFingerTip", "leftLittleFingerIntermediateBase", "leftLittleFingerIntermediateTip",
    "leftLittleFingerKnuckle", "leftLittleFingerMetacarpal", "leftLittleFingerTip",
    "leftMiddleFingerIntermediateBase", "leftMiddleFingerIntermediateTip", "leftMiddleFingerKnuckle",
    "leftMiddleFingerMetacarpal", "leftMiddleFingerTip", "leftRingFingerIntermediateBase",
    "leftRingFingerIntermediateTip", "leftRingFingerKnuckle", "leftRingFingerMetacarpal",
    "leftRingFingerTip", "leftShoulder", "leftThumbIntermediateBase", "leftThumbIntermediateTip",
    "leftThumbKnuckle", "leftThumbTip", "neck1", "neck2", "neck3", "neck4", "rightArm",
    "rightForearm", "rightHand", "rightIndexFingerIntermediateBase", "rightIndexFingerIntermediateTip",
    "rightIndexFingerKnuckle", "rightIndexFingerMetacarpal", "rightIndexFingerTip",
    "rightLittleFingerIntermediateBase", "rightLittleFingerIntermediateTip", "rightLittleFingerKnuckle",
    "rightLittleFingerMetacarpal", "rightLittleFingerTip", "rightMiddleFingerIntermediateBase",
    "rightMiddleFingerIntermediateTip", "rightMiddleFingerKnuckle", "rightMiddleFingerMetacarpal",
    "rightMiddleFingerTip", "rightRingFingerIntermediateBase", "rightRingFingerIntermediateTip",
    "rightRingFingerKnuckle", "rightRingFingerMetacarpal", "rightRingFingerTip", "rightShoulder",
    "rightThumbIntermediateBase", "rightThumbIntermediateTip", "rightThumbKnuckle", "rightThumbTip",
    "spine1", "spine2", "spine3", "spine4", "spine5", "spine6", "spine7",
]
_EGODEX_IDX = {n: i for i, n in enumerate(EGODEX_JOINTS)}


def _egodex_hand(side, color):
    """Per-side EgoDex group: 5 finger chains as bones off the wrist (``<side>Hand``),
    which also carries a quaternion pose axis. The arm chain (shoulder/arm/forearm)
    is intentionally omitted -- those joints sit behind/outside the egocentric view and
    would project as long stray lines. Edges/wrist are joint-INDICES into the pose."""
    H = f"{side}Hand"
    names = []
    for fg in ("Index", "Middle", "Ring", "Little"):
        ch = [H] + [f"{side}{fg}Finger{j}" for j in
                    ("Metacarpal", "Knuckle", "IntermediateBase", "IntermediateTip", "Tip")]
        names += list(zip(ch, ch[1:]))
    th = [H] + [f"{side}Thumb{j}" for j in ("Knuckle", "IntermediateBase", "IntermediateTip", "Tip")]
    names += list(zip(th, th[1:]))
    edges = [(_EGODEX_IDX[a], _EGODEX_IDX[b]) for a, b in names]
    return {"key": "observation.pose", "kind": "hand7d", "color": color, "dot": 3,
            "label": f"{side[0].upper()}-hand", "edges_idx": edges, "wrist_idx": _EGODEX_IDX[H],
            "joint_idxs": sorted({i for e in edges for i in e})}


def _pose(key, color, label, length=0.05):
    """6-DoF pose [pos(3), quat_wxyz(4)] -> position dot + orientation axis triad."""
    return {"key": key, "kind": "pose", "color": color, "dot": 5, "label": label, "length": length}


def _egoverse_spec(hand_edges):
    """EgoVerse viz spec; only the 21-keypoint hand topology differs per capture
    rig (mecka/scale = MediaPipe, aria = Project Aria MPS)."""
    return {
        "frame": "camera",  # EgoVerse converter stores hand data in camera frame
        "image": naming.image_key("ego"),
        "intrinsics": naming.intrinsics_key("ego"),
        "extrinsics": naming.extrinsics_key("ego"),
        "groups": [                              # projected onto the RGB
            _kp("left", _GREEN, hand_edges), _kp("right", _CYAN, hand_edges),
            _pose(naming.wrist_pose_key("left"), _GREEN, "L-wrist"),
            _pose(naming.wrist_pose_key("right"), _CYAN, "R-wrist"),
            _pose(naming.ee_pose_key("left"), _RED, "L-ee"),
            _pose(naming.ee_pose_key("right"), _ORANGE, "R-ee"),
        ],
        # numeric-only readouts (top-left panel). head_pose is the CAMERA's own
        # world pose -> not projectable into its own view, shown as text.
        "readouts": [(naming.HEAD_POSE, "head", "pose7"),
                     (naming.EYE_GAZE, "gaze", "vec3")],
        "gaze": naming.EYE_GAZE,                 # gaze arrow from principal point (when valid)
    }


# source -> viz spec. `frame`: "camera" (project via intrinsics) or "world"
# (transform via extrinsics first, like AnyData). `groups`: features to overlay.
# NOTE: keep more-specific keys (egoverse_aria) resolvable -- detect_source picks
# the LONGEST key contained in the dataset name, even under a --source override.
SOURCE_SPECS = {
    "egoverse_aria": _egoverse_spec(ARIA_HAND_EDGES),
    "egoverse": _egoverse_spec(HAND_EDGES),
    # AgiBotWorld: robot, no hand keypoints. Head cam is the main canvas; the two
    # end-effector poses (from the state vector's end/position + end/orientation
    # leaves) are projected onto it via the head intrinsics/extrinsics; the wrist
    # cameras go in top-corner insets. Proprio + annotations fill the panels.
    "agibotworld": {
        "kind": "multicam_robot",
        "main_cam": naming.image_key("head"),
        "intrinsics": naming.intrinsics_key("head"),
        "extrinsics": naming.extrinsics_key("head"),
        # Candidate wrist-view insets; filtered to those the dataset actually ships,
        # so gripper shows the RGB wrist cams and dexhand only the head camera.
        "insets": [naming.image_key("hand_left"), naming.image_key("hand_right")],
        "state": naming.STATE,
        "action": naming.ACTION,
        # AgiBot stores end/orientation as xyzw (per any4lerobot: "left_xyzw"/
        # "right_xyzw"); quat_wxyz_to_R wants wxyz, so we reorder before rotating.
        "ee": {"pos_leaf": "end/position", "quat_leaf": "end/orientation", "n_ee": 2,
               "quat_order": "xyzw", "colors": [_RED, _ORANGE], "labels": ["EE-L", "EE-R"]},
        # extra numeric readouts pulled from the state vector by leaf name
        "state_readouts": [("gripper", "effector/position"), ("waist", "waist/position"),
                           ("head", "head/position")],
        "annotations": [("task", "task"), ("scene", "scene"),
                        ("subtask", "subtask"), ("skill", "skill")],
    },
    # EgoDex: egocentric human hand/body tracking. observation.pose is (J, 7) =
    # per-joint [x,y,z, qw,qx,qy,qz] in the CAMERA frame (the converter maps world
    # -> camera, matching egoverse). Draw per-hand skeletons (finger bones) + a
    # wrist pose-axis triad, projected directly via intrinsics.
    "egodex": {
        "frame": "camera",
        "image": naming.image_key("ego"),
        "intrinsics": naming.intrinsics_key("ego"),
        "extrinsics": naming.extrinsics_key("ego"),
        "groups": [_egodex_hand("left", _GREEN), _egodex_hand("right", _CYAN)],
        # per-hand tracking confidence, shown in the top-left panel (-1 = unknown,
        # the converter's fill for raw files missing the confidences group)
        "conf": "observation.pose_confidence",
    },
    # HumanoidEveryday: humanoid, no camera extrinsics -> nothing to project. Head
    # image + proprio/action/ee-pose panels + task text (smoke-verify the schema).
    "humanoideveryday": {
        "kind": "proprio_panel",
        "main_cam": naming.image_key("head"),
        "vectors": [("action", naming.ACTION), ("state", naming.STATE), ("imu", "observation.imu")],
        "ee_mats": [("EE-L", naming.ee_pose_key("left")), ("EE-R", naming.ee_pose_key("right"))],
    },
}


def detect_source(name: str, override: str | None) -> str:
    """Longest spec key contained in the dataset name wins (so ``egoverse_aria``
    beats ``egoverse``); a --source override still refines to a more specific
    variant of itself when the name identifies one (e.g. --source egoverse on an
    egoverse_aria path picks the aria hand topology)."""
    low = name.lower()
    matches = [s for s in SOURCE_SPECS if s in low]
    if override:
        refined = [s for s in matches if s.startswith(override)]
        return max(refined, key=len) if refined else override
    if matches:
        return max(matches, key=len)
    raise SystemExit(
        f"could not infer source for {name!r}; pass --source (known: {sorted(SOURCE_SPECS)})")


def resolve_root(name: str, base: str) -> Path:
    p = Path(name)
    if (p / "meta" / "info.json").exists():
        return p
    for cand in (Path(base) / name / "merged", Path(base) / name, Path(base) / name / "shard-00"):
        if (cand / "meta" / "info.json").exists():
            return cand
    raise SystemExit(f"dataset {name!r} not found under {base} (or as a dataset path)")


def load_episode(root: Path, ep: int, cameras=None, max_frames=None) -> LiteEpisode:
    """Direct reader -- LeRobotDataset can't load our annotated datasets (see reader.py)."""
    return LiteEpisode(root, ep, cameras=cameras, max_frames=max_frames)


def _np(v) -> np.ndarray:
    return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)


def _to_hwc_uint8(t) -> np.ndarray:
    a = _np(t)
    if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[2] not in (1, 3):  # CHW -> HWC
        a = np.transpose(a, (1, 2, 0))
    if a.dtype != np.uint8:
        a = (a * 255).clip(0, 255).astype(np.uint8) if float(a.max()) <= 1.0 else a.astype(np.uint8)
    return np.ascontiguousarray(a)


def _valid_rows(pts: np.ndarray) -> np.ndarray:
    """Drop rows that are the IGNORE sentinel."""
    return pts[~(np.abs(pts - IGNORE) < _IGNORE_TOL).all(axis=1)]


def _readout_lines(s: dict, key: str, label: str, kind: str) -> list[str]:
    """Format a feature as numeric text line(s); 'n/a' when fully IGNORE'd."""
    v = _np(s[key]).reshape(-1)
    if np.all(np.abs(v - IGNORE) < _IGNORE_TOL):
        return [f"{label}: n/a"]
    if kind == "pose7":                                   # [pos(3), quat_wxyz(4)]
        p, q = v[:3], v[3:7]
        return [f"{label} xyz: {p[0]:+.2f} {p[1]:+.2f} {p[2]:+.2f}",
                f"{label} quat: {q[0]:+.2f} {q[1]:+.2f} {q[2]:+.2f} {q[3]:+.2f}"]
    if kind == "vec3":
        return [f"{label}: {v[0]:+.2f} {v[1]:+.2f} {v[2]:+.2f}"]
    return [f"{label}: {np.round(v, 2).tolist()}"]


def render(ds: LiteEpisode, spec: dict, max_frames: int | None):
    intr_k = spec["intrinsics"]
    n = len(ds) if max_frames is None else min(len(ds), max_frames)
    frames = []
    for i in range(n):
        s = ds.frame(i)
        img = _to_hwc_uint8(s["image"])                       # RGB HWC uint8
        K = _np(s[intr_k]).reshape(3, 3)
        ext = _np(s[spec["extrinsics"]]).reshape(4, 4) if spec["frame"] == "world" else None
        drawn = []                                            # labels actually rendered this frame
        extra_info = []                                       # extra top-left panel lines (e.g. conf)
        for g in spec["groups"]:
            v = _np(s[g["key"]]).reshape(-1)
            if g.get("kind") == "skeleton":                   # hand keypoints -> bones + joints
                pts = v.reshape(g["shape"])
                if np.all(np.abs(pts - IGNORE) < _IGNORE_TOL):
                    continue                                  # hand out of view / absent
                cam = pts if ext is None else points_to_camera_frame(pts, ext)
                img = draw_skeleton(img, cam, g["edges"], K, g["color"], g["dot"])
                drawn.append(g["label"])
                continue
            if g.get("kind") == "pose":                       # [pos(3), quat_wxyz(4)] wrist / ee
                if np.all(np.abs(v[:7] - IGNORE) < _IGNORE_TOL):
                    continue                                  # pose ignored this frame
                pos, R = v[:3].astype(np.float64), quat_wxyz_to_R(v[3:7])
                if ext is not None:                           # world -> camera
                    pos = points_to_camera_frame(pos[None], ext)[0]
                    R = np.linalg.inv(ext)[:3, :3] @ R
                px, depth = project_to_image(pos[None], K)
                if depth[0] > 1e-4:                           # in front of camera
                    img = draw_points(img, px, g["color"], g["dot"])
                    img = draw_pose_axes(img, pos, R, K, length=g.get("length", 0.05))
                    drawn.append(g["label"])
                continue
            if g.get("kind") == "hand7d":                     # egodex per-joint [t(3), quat wxyz(4)]
                P = v.reshape(-1, 7)
                cam = P[:, :3] if ext is None else points_to_camera_frame(P[:, :3], ext)
                img = draw_skeleton_indexed(img, cam, g["edges_idx"], K, g["color"], g["dot"])
                wi = g["wrist_idx"]                            # wrist pose axis from the quaternion
                pw, depth_w = project_to_image(cam[wi][None], K)
                if depth_w[0] > 1e-4:
                    R = quat_wxyz_to_R(P[wi, 3:7])
                    R_cam = (np.linalg.inv(ext)[:3, :3] @ R) if ext is not None else R
                    img = draw_pose_axes(img, cam[wi], R_cam, K, length=0.07)
                if spec.get("conf") and spec["conf"] in s:     # per-hand tracking confidence
                    cvec = _np(s[spec["conf"]]).reshape(-1)
                    ci = cvec[g.get("joint_idxs") or [wi]]
                    extra_info.append((f"{g['label']} conf: unknown" if (ci < 0).all() else
                                       f"{g['label']} conf: {ci.mean():.2f} (wrist {cvec[wi]:.2f})",
                                       g["color"]))
                drawn.append(g["label"])
                continue
            pts = v.reshape(g["shape"]) if "shape" in g else v[: g["take"]].reshape(1, 3)
            pts = _valid_rows(pts)
            if len(pts) == 0:                                 # whole group ignored this frame
                continue
            cam = pts if ext is None else points_to_camera_frame(pts, ext)
            px, depth = project_to_image(cam, K)
            px = px[depth > 1e-4]                             # cull points behind the camera
            img = draw_points(img, px, g["color"], g["dot"], g.get("connect", False))

        # eye-gaze arrow from the principal point (camera-frame direction; skipped
        # when the gaze stream is IGNORE'd, e.g. the whole `scale` subset)
        if spec.get("gaze") and spec.get("frame") == "camera":
            gaze = _np(s[spec["gaze"]]).reshape(-1)
            if not np.all(np.abs(gaze - IGNORE) < _IGNORE_TOL):
                img = draw_gaze_arrow(img, gaze, K)

        # top-left panel: frame counter + numeric readouts (head_pose / eye_gaze)
        info = [(f"ep{ds.ep}  {i + 1}/{n}  t={s['timestamp']:.2f}s", (255, 255, 255))]
        for key, label, kind in spec.get("readouts", []):
            info += [(ln, (190, 215, 255)) for ln in _readout_lines(s, key, label, kind)]
        info += extra_info
        img = draw_text_panel(img, info, anchor="tl")

        # top-right legend (grey = that overlay was IGNORE'd / off-screen this frame)
        fs = font_scale(img, 0.42)
        for j, g in enumerate(spec["groups"]):
            lit = g["label"] in drawn
            put_text(img, g["label"], (img.shape[1] - int(82 * fs / 0.42), int((18 + 15 * j) * fs / 0.42)),
                     color=g["color"] if lit else (110, 110, 110), scale=fs, thick=max(1, round(fs / 0.42)))

        # bottom panel: every per-frame annotation string (task / name / subtask / scene)
        lines = [(f"{label}: {s[field]}", (235, 235, 235))
                 for label, field in ANNOTATION_FIELDS if isinstance(s.get(field), str) and s[field]]
        if lines:
            img = draw_text_panel(img, lines, anchor="bl")
        frames.append(img)
    return frames


def total_episodes(root: Path) -> int:
    import json
    info = json.loads((root / "meta" / "info.json").read_text())
    return int(info.get("total_episodes") or info.get("episodes") or 0)


def select_episodes(listed: list[int], num: int, total: int, seed: int) -> list[int]:
    """Pick exactly ``num`` episode indices: the explicitly ``listed`` ones first
    (deduped, invalid/out-of-range dropped), truncated if there are too many;
    if too few, top up by random-sampling the remaining indices (seeded)."""
    import random
    seen, picked = set(), []
    for e in listed:
        if 0 <= e < total and e not in seen:
            seen.add(e); picked.append(e)
        elif not (0 <= e < total):
            print(f"[viz] WARN episode {e} out of range [0,{total}) -- skipped", flush=True)
    if len(picked) >= num:
        return picked[:num]
    pool = [e for e in range(total) if e not in seen]
    extra = random.Random(seed).sample(pool, min(num - len(picked), len(pool)))
    return picked + sorted(extra)


def _leaf_indices(names, leaf: str) -> list[int]:
    """Indices in a feature's per-dim ``names`` whose name is ``"<leaf>/<i>"``."""
    return [i for i, nm in enumerate(names or []) if nm.rsplit("/", 1)[0] == leaf]


def render_agibot(ds: LiteEpisode, spec: dict, max_frames: int | None):
    """Robot layout: head camera main + the two end-effector poses projected onto
    it (dot + axis triad, from the state vector's end/position + end/orientation),
    wrist-camera insets top-right, proprio + annotations in text panels."""
    main_k, intr_k, ext_k = spec["main_cam"], spec["intrinsics"], spec["extrinsics"]
    state_names = ds.names.get(spec["state"]) or []
    ee = spec["ee"]
    pos_idx = _leaf_indices(state_names, ee["pos_leaf"])    # 3 * n_ee
    quat_idx = _leaf_indices(state_names, ee["quat_leaf"])  # 4 * n_ee
    n = len(ds) if max_frames is None else min(len(ds), max_frames)
    frames = []
    for i in range(n):
        s = ds.frame(i)
        img = _to_hwc_uint8(s[main_k]).copy()
        H, W = img.shape[:2]
        K = _np(s[intr_k]).reshape(3, 3)
        w2c = np.linalg.inv(_np(s[ext_k]).reshape(4, 4).astype(np.float64))  # world -> head cam
        state = _np(s[spec["state"]]).reshape(-1)

        # project each end-effector: position dot (+ orientation axis triad)
        for k in range(ee["n_ee"]):
            if len(pos_idx) < 3 * (k + 1):
                break
            pc = (w2c @ np.append(state[pos_idx[3 * k:3 * k + 3]].astype(np.float64), 1.0))[:3]
            if pc[2] <= 1e-4:                                  # behind the camera
                continue
            px, _ = project_to_image(pc[None], K)
            img = draw_points(img, px, ee["colors"][k], 6)
            if len(quat_idx) >= 4 * (k + 1):
                q = state[quat_idx[4 * k:4 * k + 4]]
                if ee.get("quat_order") == "xyzw":             # -> wxyz for quat_wxyz_to_R
                    q = q[[3, 0, 1, 2]]
                R_cam = w2c[:3, :3] @ quat_wxyz_to_R(q)
                img = draw_pose_axes(img, pc, R_cam, K, length=0.08)

        # wrist-camera insets, side-by-side top-right
        insets = [ik for ik in spec.get("insets", []) if ik in s]
        iw = min(160, (W - 12) // max(len(insets), 1))
        x0 = W - len(insets) * (iw + 6) - 2
        for j, ik in enumerate(insets):
            paste_inset(img, _to_hwc_uint8(s[ik]), x0 + j * (iw + 6), 6, iw, label=ik.split(".")[-1])

        # top-left panel: counter + EE positions + selected state leaves
        info = [(f"ep{ds.ep}  {i + 1}/{n}  t={s['timestamp']:.2f}s", (255, 255, 255))]
        for k in range(ee["n_ee"]):
            if len(pos_idx) >= 3 * (k + 1):
                p = state[pos_idx[3 * k:3 * k + 3]]
                info.append((f"{ee['labels'][k]} xyz: {p[0]:+.2f} {p[1]:+.2f} {p[2]:+.2f}", ee["colors"][k]))
        for label, leaf in spec.get("state_readouts", []):
            idx = _leaf_indices(state_names, leaf)
            if idx:
                info.append((f"{label}: " + " ".join(f"{state[j]:+.2f}" for j in idx[:4]), (190, 215, 255)))
        img = draw_text_panel(img, info, anchor="tl")

        # bottom panel: per-frame annotations (task / scene / subtask / skill)
        lines = [(f"{label}: {s[field]}", (235, 235, 235))
                 for label, field in spec.get("annotations", []) if isinstance(s.get(field), str) and s[field]]
        if lines:
            img = draw_text_panel(img, lines, anchor="bl")
        frames.append(img)
    return frames


def render_proprio(ds: LiteEpisode, spec: dict, max_frames: int | None):
    """No-projection layout (e.g. HumanoidEveryday: no camera extrinsics). Head image
    + a top-left panel of proprio/action vectors and EE-pose translations + task."""
    img_k = spec["main_cam"]
    n = len(ds) if max_frames is None else min(len(ds), max_frames)
    frames = []
    for i in range(n):
        s = ds.frame(i)
        img = _to_hwc_uint8(s[img_k]).copy()
        info = [(f"ep{ds.ep}  {i + 1}/{n}  t={s['timestamp']:.2f}s", (255, 255, 255))]
        for label, key in spec.get("vectors", []):
            if key in s:
                v = _np(s[key]).reshape(-1)
                info.append((f"{label}[{v.size}]: " + " ".join(f"{x:+.2f}" for x in v[:8])
                             + ("…" if v.size > 8 else ""), (190, 215, 255)))
        for label, key in spec.get("ee_mats", []):
            if key in s:
                t = _np(s[key]).reshape(4, 4)[:3, 3]
                info.append((f"{label} xyz: {t[0]:+.2f} {t[1]:+.2f} {t[2]:+.2f}", (120, 220, 120)))
        img = draw_text_panel(img, info, anchor="tl")
        if isinstance(s.get("task"), str) and s["task"]:
            img = draw_text_panel(img, [(f"task: {s['task']}", (235, 235, 235))], anchor="bl")
        frames.append(img)
    return frames


def _spec_cameras(spec: dict) -> list[str]:
    """Camera feature keys the reader must decode for this spec."""
    if spec.get("kind") in ("multicam_robot",):
        return [spec["main_cam"], *spec.get("insets", [])]
    return [spec.get("image") or spec["main_cam"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="dataset name (e.g. EgoVerse_Mecka) or a dataset path")
    ap.add_argument("--episode", type=int, nargs="*", default=[0],
                    help="episode index/indices to prioritise (default [0])")
    ap.add_argument("--num-episodes", type=int, default=None,
                    help="total episodes to visualise; --episode ones first, then random-sample to fill "
                         "(extra --episode entries beyond this are dropped). Default = len(--episode)")
    ap.add_argument("--seed", type=int, default=0, help="seed for random top-up sampling")
    ap.add_argument("--max-frames", type=int, default=None, help="cap frames rendered per episode")
    ap.add_argument("--out", default="./viz_videos", help="output dir (default ./viz_videos)")
    ap.add_argument("--source", default=None, help=f"force source spec {sorted(SOURCE_SPECS)}")
    ap.add_argument("--root", default=os.environ.get("UNIDATA_OUT", "."),
                    help="base dir holding <dataset>/ (default $UNIDATA_OUT)")
    args = ap.parse_args()

    root = resolve_root(args.dataset, args.root)
    source = detect_source(str(root), args.source)  # full path so variant keys (egoverse_aria) resolve
    spec = SOURCE_SPECS[source]
    total = total_episodes(root)
    num = args.num_episodes if args.num_episodes is not None else len(args.episode)
    episodes = select_episodes(args.episode, num, total, args.seed)
    print(f"[viz] dataset={args.dataset} -> {root}  source={source}  "
          f"total_episodes={total}  visualizing {len(episodes)}: {episodes}", flush=True)

    cams = _spec_cameras(spec)
    render_fn = {"multicam_robot": render_agibot, "proprio_panel": render_proprio}.get(
        spec.get("kind"), render)
    os.makedirs(args.out, exist_ok=True)
    for ep in episodes:
        ds = load_episode(root, ep, cameras=cams, max_frames=args.max_frames)
        frames = render_fn(ds, spec, args.max_frames)
        # Path(dir)/"<abs>_ep..mp4" would drop `dir` when dataset is a path -> use a basename.
        stem = Path(args.dataset.rstrip("/")).name or "dataset"
        out_path = Path(args.out) / f"{stem}_ep{ep}.mp4"
        write_video(out_path, frames, ds.fps)
        print(f"[viz] episode {ep}: {len(frames)} frames, fps={ds.fps} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
