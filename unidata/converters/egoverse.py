"""EgoVerse -> LeRobot v3.

Each episode is a Zarr v3 store::

    EgoVerse/<timestamp>/{zarr.json, images.front_1/, obs_head_pose/,
        left|right.obs_{keypoints,wrist_pose,ee_pose}/, obs_eye_gaze/,
        annotations/, ...}

Numeric arrays read fine through ``zarr.open``; the variable-length JPEG image
array does not, so we vendor AnyData's shard reader (``ZarrImageReader``, which
needs ``zstandard``). Hand keypoints and wrist/ee poses are transformed from
world into the CAMERA frame (via inv(head pose), matching AnyData); the
camera-to-world ``extrinsics`` (and raw ``head_pose``/``eye_gaze``) are still
stored. ``eye_gaze`` is kept in its native frame (no transform).

Per-session context beyond the base observations (was previously dropped):
  - ``annotations`` -- ``{text,start_idx,end_idx}`` sub-instruction segments ->
    per-frame ``subtask`` string (scale/mecka ~99%; aria has none). ``scene``
    (mecka: ``scene_desc``) and ``task_name`` are kept as episode-constant
    ``scene`` / ``task_name`` fields. All three are interned by the writer to
    ``<field>_index`` + ``meta/<field>.parquet`` (see ``ANNOTATION_FIELDS``).
  - camera intrinsics are read PER SESSION when shipped (scale
    ``camera_intrinsics``, mecka ``intrinsics``, rescaled to the output
    resolution); aria / missing / empty fall back to the estimate.
Sessions flagged ``is_deleted`` / ``processing_error`` are skipped.

Human egocentric data (no robot action) -> observation features only. The -1000
``IGNORE`` sentinel marks missing per-hand data at two levels (matching AnyData):
an absent per-hand stream (single-arm embodiments), AND a per-frame out-of-view
hand (all-zero source keypoints). The feature schema stays fixed across episodes.

Subsets: EgoVerse mixes resolutions/intrinsics by embodiment (MECKA=360x640,
scale/aria=480x640). Convert one homogeneous subset at a time via the dataset key
``egoverse_<subset>`` (``egoverse_mecka`` / ``egoverse_scale`` / ``egoverse_aria``)
so dataset_info's frozen schema is valid -- see ``SUBSETS`` below.

**TAKE SPLITTING**: aria sessions are many TAKES of the same task stitched together
(between-take pauses of 0.8-18 s; task state resets across them), so one session
must NOT become one episode -- an action chunk crossing a take boundary is garbage.
Sessions shipping the per-frame ``obs_rgb_timestamps_ns`` array (aria; mecka/scale
lack it and are continuous single takes) are EXPANDED at discover() time into one
ref per take, segmented on capture-timestamp gaps > ``TAKE_GAP_MS`` (intra-take
spacing is a constant 1/fps; the gap distribution has no grey zone). Takes shorter
than ``MIN_TAKE_FRAMES`` (idle/transition fragments) are dropped. ``source_id``
then carries ``<session>#take<j>[<start>:<end>]``. Matches (and supersedes) the
one-off scripts/resplit_egoverse_aria_takes.py surgery of 2026-07-13.
"""
from __future__ import annotations

import json
import os
import struct
from typing import Any, Iterator
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import zarr
import zstandard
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
IGNORE = np.float32(-1000.0)
TAKE_GAP_MS = 100.0     # capture-timestamp gap that separates takes (intra-take = 33.33ms)
MIN_TAKE_FRAMES = 30    # drop takes shorter than 30 timesteps
_TS_ARRAY = "obs_rgb_timestamps_ns"
_ARIA_FL_SCALE = 133.25430222
_MECKA = (250.82, 251.00, 320.61, 184.42)
_SCALE = (214.134, 256.968, 324.593, 260.146)

# Per-dim names recorded in info.json so every column is self-describing (poses are
# camera-frame except eye_gaze, which stays native -- see module docstring).
_POSE_NAMES = ["x", "y", "z", "qw", "qx", "qy", "qz"]   # xyz + quaternion (wxyz)
_GAZE_NAMES = ["gaze_x", "gaze_y", "gaze_z"]            # 3-D eye-gaze vector
_KEYPOINT_NAMES = {"axes": ["keypoint", "xyz"]}         # (21, 3): 21 hand keypoints x (x,y,z)


def _intrinsics(embodiment: str, h: int, w: int) -> np.ndarray:
    emb = embodiment.lower()
    if emb.startswith("mecka"):
        fx, fy, cx, cy = _MECKA
    elif emb.startswith("scale"):
        fx, fy, cx, cy = _SCALE
    else:  # Aria (default)
        fl = _ARIA_FL_SCALE * (h / 240.0)
        fx, fy, cx, cy = fl, fl, w / 2.0, h / 2.0
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)


def _K_from_ci(ci, w_out: int, h_out: int, fx, fy, cx, cy, rw, rh):
    """3x3 K from a per-session intrinsics dict, rescaled from its native (rw,rh)
    resolution to the output (w_out,h_out). Returns None when fields are missing (e.g.
    mecka's occasional empty ``{}``) so the caller falls back to the estimate."""
    if not isinstance(ci, dict) or not ci:
        return None
    try:
        fxv, fyv, cxv, cyv = float(ci[fx]), float(ci[fy]), float(ci[cx]), float(ci[cy])
        rwv, rhv = float(ci.get(rw) or w_out), float(ci.get(rh) or h_out)
    except (KeyError, TypeError, ValueError):
        return None
    sx, sy = w_out / rwv, h_out / rhv
    return np.array([[fxv * sx, 0.0, cxv * sx],
                     [0.0, fyv * sy, cyv * sy],
                     [0.0, 0.0, 1.0]], dtype=np.float32)


def _head_pose_to_c2w(head_pose: np.ndarray) -> np.ndarray:
    """[x,y,z,qw,qx,qy,qz] (T_camera_to_world) -> 4x4 float32."""
    quat_xyzw = head_pose[[4, 5, 6, 3]]
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = head_pose[:3]
    return T


def _world_to_cam_points(pts_world: np.ndarray, T_w2c: np.ndarray) -> np.ndarray:
    """(K,3) world positions -> camera frame (matches AnyData)."""
    h = np.hstack([pts_world, np.ones((pts_world.shape[0], 1))])
    return (T_w2c @ h.T).T[:, :3].astype(np.float32)


def _world_pose_to_cam(pose7: np.ndarray, T_w2c: np.ndarray) -> np.ndarray:
    """[x,y,z,qw,qx,qy,qz] world pose -> camera-frame [x,y,z,qw,qx,qy,qz]."""
    T_ww = np.eye(4)
    T_ww[:3, :3] = Rotation.from_quat(pose7[[4, 5, 6, 3]]).as_matrix()  # wxyz -> xyzw
    T_ww[:3, 3] = pose7[:3]
    T_wc = T_w2c @ T_ww
    quat_xyzw = Rotation.from_matrix(T_wc[:3, :3]).as_quat()
    return np.concatenate([T_wc[:3, 3], quat_xyzw[[3, 0, 1, 2]]]).astype(np.float32)  # -> wxyz


def _read_array(path: str) -> np.ndarray | None:
    if not os.path.isdir(path):
        return None
    return np.asarray(zarr.open(path, mode="r")[:])


def _valid_head_len(head: np.ndarray) -> int:
    """Frames before the tail padding (zero-norm quaternions) -- the converted
    episode length. Shared by iter_frames and the take splitter so both agree."""
    norms = np.linalg.norm(head[:, 3:7], axis=1)
    if not (norms > 1e-6).all():
        return int(np.argmin(norms > 1e-6))
    return head.shape[0]



def find_zarr_files(raw_root, max_workers=128):
    with os.scandir(raw_root) as it:
        candidates = [os.path.join(e.path, "zarr.json") for e in it]
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        hits = ex.map(os.path.exists, candidates)
    return [os.path.dirname(p) for p, ok in zip(candidates, hits) if ok]

class ZarrImageReader:
    """Lazy reader for EgoVerse's variable_length_bytes JPEG arrays.

    Two on-disk layouts exist (the upstream April-2026 reprocessing changed the
    chunking; both are valid zarr v3, NOT corruption):
      - OLD: ``sharding_indexed`` — one big shard file under ``c/`` holding many
        zstd-compressed JPEGs plus a trailing shard index (ported from AnyData);
      - NEW: ``chunk_shape=[1]`` + codecs [vlen-bytes, zstd] — one file per
        frame at ``c/<i>``: zstd-compressed, 8-byte vlen header, then JPEG.
    """

    def __init__(self, zarr_dir: str, n_frames: int) -> None:
        self.n_frames = n_frames
        self._dctx = zstandard.ZstdDecompressor()
        self._chunks: list[dict] = []
        self._per_frame_dir: str | None = None
        with open(os.path.join(zarr_dir, "zarr.json")) as f:
            _meta = json.load(f)
        if _meta["codecs"][0]["name"] != "sharding_indexed":
            # NEW per-frame layout: read chunks lazily in read_frame.
            self._per_frame_dir = os.path.join(zarr_dir, "c")
            return
        chunk_dir = os.path.join(zarr_dir, "c")
        if not os.path.isdir(chunk_dir):
            return
        chunk_ids = sorted(int(f) for f in os.listdir(chunk_dir) if f.isdigit())
        if not chunk_ids:
            return
        with open(os.path.join(zarr_dir, "zarr.json")) as f:
            meta = json.load(f)
        inner = meta["codecs"][0]["configuration"]["chunk_shape"][0]
        outer = meta["chunk_grid"]["configuration"]["chunk_shape"][0]
        subs = outer // inner
        for cid in chunk_ids:
            path = os.path.join(chunk_dir, str(cid))
            if not os.path.exists(path):
                continue
            data = open(path, "rb").read()
            index_size = subs * 16 + 4
            self._chunks.append({
                "data": data,
                "index": data[-index_size:-4],
                "start": cid * subs,
                "end": min(cid * subs + subs, n_frames),
            })

    def read_frame(self, i: int) -> np.ndarray | None:
        if i >= self.n_frames:
            return None
        if self._per_frame_dir is not None:
            path = os.path.join(self._per_frame_dir, str(i))
            try:
                dec = self._dctx.decompress(
                    open(path, "rb").read(), max_output_size=64_000_000
                )
                return cv2.imdecode(np.frombuffer(dec[8:], np.uint8), cv2.IMREAD_COLOR)
            except Exception:
                return None
        for ch in self._chunks:
            if ch["start"] <= i < ch["end"]:
                li = i - ch["start"]
                off = struct.unpack("<Q", ch["index"][li * 16:li * 16 + 8])[0]
                nb = struct.unpack("<Q", ch["index"][li * 16 + 8:li * 16 + 16])[0]
                if off == 0xFFFFFFFFFFFFFFFF or nb > len(ch["data"]):
                    return None
                try:
                    dec = self._dctx.decompress(ch["data"][off:off + nb])
                    return cv2.imdecode(np.frombuffer(dec[8:], np.uint8), cv2.IMREAD_COLOR)
                except Exception:
                    return None
        return None

class EgoVerseConverter(BaseConverter):
    name = "EgoVerse"

    _HANDS = ("left", "right")

    # Fallback task language for sessions with an empty ``task_description``. In a
    # full scan this only ever happens for MECKA_BIMANUAL sessions (16.9% of mecka,
    # 0% of scale/aria).
    _DEFAULT_TASK = "a person performs the task"

    # Per-frame string annotations (besides ``task``), interned by the writer to
    # <field>_index + meta/<field>.parquet. subtask = the per-segment sub-instruction
    # from the raw ``annotations`` array; scene / task_name are episode-constant context.
    ANNOTATION_FIELDS = ("subtask", "scene", "task_name")

    SUBSETS = {"mecka": ("mecka",), "scale": ("scale",), "aria": ("aria",)}

    def discover(self, raw_root: str) -> list[Any]:
        refs = sorted(find_zarr_files(raw_root))
        if self.subset:
            prefixes = self.SUBSETS[self.subset]
            refs = self._filter_embodiment(refs, prefixes)
            print(f"[egoverse] subset={self.subset}: {len(refs)} sessions match {prefixes}", flush=True)
        return self._expand_takes(refs)

    @staticmethod
    def _split_ref(ref: Any) -> tuple[str, int | None, int | None, int | None]:
        """A ref is either a whole session dir (mecka/scale) or a per-take tuple
        ``(session, start, end, take_idx)`` produced by ``_expand_takes`` (aria)."""
        if isinstance(ref, tuple):
            return ref
        return ref, None, None, None

    def _expand_takes(self, refs: list[str]) -> list[Any]:
        """Expand sessions that ship ``obs_rgb_timestamps_ns`` (aria) into one ref
        per TAKE: segment on capture-timestamp gaps > TAKE_GAP_MS within the
        head-pose-truncated frame range, drop takes < MIN_TAKE_FRAMES. Sessions
        without the array pass through whole. Threaded -- NFS latency-bound."""

        def expand(ref: str) -> list[Any]:
            ts_path = os.path.join(ref, _TS_ARRAY)
            if not os.path.isdir(ts_path):
                return [ref]
            head = _read_array(os.path.join(ref, "obs_head_pose"))
            if head is None or head.shape[0] == 0:
                return [ref]   # iter_frames will skip it anyway
            n = _valid_head_len(head)
            ts = np.asarray(zarr.open(ts_path, mode="r")[:]).astype(np.int64)[:n]
            if len(ts) < 2:
                return []
            gaps = np.where(np.diff(ts) / 1e6 > TAKE_GAP_MS)[0]
            bounds = np.concatenate([[0], gaps + 1, [len(ts)]])
            segs = [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])
                    if b - a >= MIN_TAKE_FRAMES]
            return [(ref, a, b, j) for j, (a, b) in enumerate(segs)]

        with ThreadPoolExecutor(max_workers=64) as ex:
            out = [r for sub in ex.map(expand, refs) for r in sub]
        n_takes = sum(1 for r in out if isinstance(r, tuple))
        if n_takes:
            print(f"[egoverse] take-split: {len(refs)} sessions -> {len(out)} refs "
                  f"({n_takes} takes; gap>{TAKE_GAP_MS:g}ms, min {MIN_TAKE_FRAMES} frames)",
                  flush=True)
        return out

    def source_id(self, ref: Any) -> str:
        """Provenance: the raw session dir relative to the EgoVerse root; per-take
        refs append the take ordinal and frame range, e.g.
        ``"2025-09-20-17-42-51-000000#take2[272:395]"``."""
        session, a, b, j = self._split_ref(ref)
        rel = self._rel_source(session)
        return rel if j is None else f"{rel}#take{j}[{a}:{b}]"

    def _filter_embodiment(self, refs: list[str], prefixes: tuple[str, ...]) -> list[str]:
        """Keep refs whose embodiment starts with one of ``prefixes``. Reads each
        session's zarr.json (threaded -- NFS latency-bound, not CPU)."""

        def match(ref: str) -> str | None:
            try:
                return ref if self._rig(ref, self._attrs(ref)).startswith(prefixes) else None
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=128) as ex:
            return [r for r in ex.map(match, refs) if r]

    @staticmethod
    def _rig(ref: str, attrs: dict) -> str:
        """Capture rig of a session. Older stores carry it in ``embodiment``
        (``mecka_*`` / ``scale_*`` / ``aria_*``); current ones label every human session
        ``human_bimanual`` / ``human_*_arm``, so fall back to rig-specific metadata."""
        emb = str(attrs.get("embodiment", "")).lower()
        if emb.startswith(("mecka", "scale", "aria", "eva")):
            return emb
        if str(attrs.get("operator") or attrs.get("lab") or "").lower() == "scale" or "camera_intrinsics" in attrs:
            return "scale"
        if os.path.isdir(os.path.join(ref, _TS_ARRAY)) or os.path.isdir(os.path.join(ref, "left.obs_aria_keypoints")):
            return "aria"
        if "scene_desc" in attrs or "episode_id" in attrs:
            return "mecka"
        return emb

    def _attrs(self, ep: str) -> dict:
        with open(os.path.join(ep, "zarr.json")) as f:
            return json.load(f).get("attributes", {})

    def _features(self, h: int, w: int) -> dict:
        feats = {
            naming.image_key(CAM): video_feature(h, w),
            naming.intrinsics_key(CAM): intrinsics_feature(),
            naming.extrinsics_key(CAM): extrinsics_feature(),
            naming.HEAD_POSE: vector_feature(7, names=_POSE_NAMES),
            naming.EYE_GAZE: vector_feature(3, names=_GAZE_NAMES),
        }
        for side in self._HANDS:
            feats[naming.hand_keypoints_key(side)] = array_feature((21, 3), names=_KEYPOINT_NAMES)
            feats[naming.wrist_pose_key(side)] = array_feature((7,), names=_POSE_NAMES)
            feats[naming.ee_pose_key(side)] = array_feature((7,), names=_POSE_NAMES)
        return feats

    def dataset_info(self, refs: list[Any]) -> DatasetInfo:
        for ref in refs:
            ep = self._split_ref(ref)[0]
            attrs = self._attrs(ep)
            if str(attrs.get("embodiment", "")).lower().startswith("eva"): # eva data is robot data without hand keypoints. we simply skip them for now
                continue
            if not os.path.isdir(os.path.join(ep, "images.front_1")):
                continue
            n_total = json.load(open(os.path.join(ep, "images.front_1", "zarr.json")))["shape"][0]
            img = ZarrImageReader(os.path.join(ep, "images.front_1"), n_total).read_frame(0)
            if img is None:
                continue
            h, w = img.shape[:2]
            return DatasetInfo(fps=int(attrs.get("fps", 30)), robot_type="human",
                               features=self._features(h, w))
        raise RuntimeError("no usable EgoVerse episode found to build schema")

    def _verify_schema(self, attrs: dict, img: np.ndarray) -> None:
        if self._expected_features is None:
            return
        eh, ew = self._expected_features[naming.image_key(CAM)]["shape"][:2]
        if tuple(img.shape[:2]) != (eh, ew):
            raise ValueError(f"image {img.shape[0]}x{img.shape[1]} != schema {eh}x{ew} "
                             f"(embodiment={attrs.get('embodiment')!r}); heterogeneous subset?")
        if self._expected_fps is not None and int(attrs.get("fps", self._expected_fps)) != self._expected_fps:
            raise ValueError(f"fps {attrs.get('fps')} != schema fps {self._expected_fps} "
                             f"(embodiment={attrs.get('embodiment')!r})")

    def iter_frames(self, ref: Any) -> Iterator[dict]:
        ref, take_a, take_b, _take_j = self._split_ref(ref)
        attrs = self._attrs(ref)
        if str(attrs.get("embodiment", "")).lower().startswith("eva"):
            return  # robot embodiment, no hand data
        if attrs.get("is_deleted") or attrs.get("processing_error") or attrs.get("zarr_processing_error"):
            return  # flagged bad/removed upstream -> skip
        task = str(attrs.get("task_description") or "").strip() or self._DEFAULT_TASK
        scene = str(attrs.get("scene") or attrs.get("scene_desc") or "")  # scale=scene, mecka=scene_desc
        task_name = str(attrs.get("task_name") or "")
        if task_name == "debug": task_name = ""  # mecka save task_name with "debug," which is meaningless"

        head = _read_array(os.path.join(ref, "obs_head_pose"))
        if head is None or head.shape[0] == 0:
            return
        # Truncate tail padding (zero-norm quaternions).
        # without the head pose, we cannot transform world->camera for hand keypoints/wrist/ee poses.
        head = head[: _valid_head_len(head)]
        n = head.shape[0]
        if n == 0:
            return
        # per-take ref -> emit only this take's frame window (indices stay session-frame)
        lo, hi = (0, n) if take_a is None else (take_a, min(take_b, n))
        if hi <= lo:
            return

        subtask = self._subtasks(ref, n)  # per-frame subtask text from the annotations array
        gaze = _read_array(os.path.join(ref, "obs_eye_gaze"))
        # Aria stores since the 2026-07 upstream re-processing hold MANO-fitted joints in obs_keypoints and the
        # original Aria-layout joints in obs_aria_keypoints. Keep the Aria layout (fingertips first) for this rig.
        kp = {s: _read_array(os.path.join(ref, f"{s}.obs_aria_keypoints")) for s in self._HANDS}
        kp = {s: v if v is not None else _read_array(os.path.join(ref, f"{s}.obs_keypoints")) for s, v in kp.items()}
        wrist = {s: _read_array(os.path.join(ref, f"{s}.obs_wrist_pose")) for s in self._HANDS}
        ee = {s: _read_array(os.path.join(ref, f"{s}.obs_ee_pose")) for s in self._HANDS}

        n_total = json.load(open(os.path.join(ref, "images.front_1", "zarr.json")))["shape"][0]
        reader = ZarrImageReader(os.path.join(ref, "images.front_1"), n_total)

        verified = False
        for i in range(lo, hi):
            img = reader.read_frame(i)
            if img is None:
                continue
            if not verified:  # raise BEFORE the first yield -> episode dropped cleanly, no partial buffer
                self._verify_schema(attrs, img)
                verified = True
            frame = {
                naming.image_key(CAM): img[..., ::-1].copy(),  # BGR -> RGB
                naming.intrinsics_key(CAM): self._frame_K(ref, attrs, img),
                naming.extrinsics_key(CAM): _head_pose_to_c2w(head[i]),
                naming.HEAD_POSE: head[i].astype(np.float32),
                naming.EYE_GAZE: (gaze[i].astype(np.float32) if gaze is not None
                                  else np.full(3, IGNORE, np.float32)),
            }
            T_w2c = np.linalg.inv(_head_pose_to_c2w(head[i]).astype(np.float64))
            for s in self._HANDS:
                kp_s = kp[s]
                kp_world = kp_s[i].reshape(21, 3) if kp_s is not None else None
                # Hand out of view: stream absent OR all-zero keypoints this frame
                # (EgoVerse's out-of-view marker) -> IGNORE the whole hand.
                if kp_world is None or np.allclose(kp_world, 0.0, atol=1e-6):
                    frame[naming.hand_keypoints_key(s)] = np.full((21, 3), IGNORE, np.float32)
                    frame[naming.wrist_pose_key(s)] = np.full(7, IGNORE, np.float32)
                    frame[naming.ee_pose_key(s)] = np.full(7, IGNORE, np.float32)
                    continue
                frame[naming.hand_keypoints_key(s)] = _world_to_cam_points(kp_world, T_w2c)
                frame[naming.wrist_pose_key(s)] = (
                    _world_pose_to_cam(wrist[s][i], T_w2c) if wrist[s] is not None
                    else np.full(7, IGNORE, np.float32))
                frame[naming.ee_pose_key(s)] = (
                    _world_pose_to_cam(ee[s][i], T_w2c) if ee[s] is not None
                    else np.full(7, IGNORE, np.float32))
            frame["task"] = task
            frame["subtask"] = subtask[i]
            frame["scene"] = scene
            frame["task_name"] = task_name
            yield frame

    def _frame_K(self, ref: str, attrs: dict, img: np.ndarray) -> np.ndarray:
        """Per-session camera intrinsics K rescaled to the output resolution.

        scale ships ``camera_intrinsics`` (fx/fy/cx/cy @ width/height) and mecka ships
        ``intrinsics`` (fl_x/fl_y/cx/cy @ w/h) PER SESSION -- read + rescale those. aria
        (and any missing/empty intrinsics) fall back to the resolution-based estimate."""
        h, w = img.shape[:2]
        emb = self._rig(ref, attrs) or "aria"
        if emb.startswith("scale"):
            K = _K_from_ci(attrs.get("camera_intrinsics"), w, h, "fx", "fy", "cx", "cy", "width", "height")
            if K is not None:
                return K
        elif emb.startswith("mecka"):
            K = _K_from_ci(attrs.get("intrinsics"), w, h, "fl_x", "fl_y", "cx", "cy", "w", "h")
            if K is not None:
                return K
            front = (attrs.get("intrinsics") or {}).get("front_1") if isinstance(attrs.get("intrinsics"), dict) else None
            if front is not None:   # current stores: 3x4 projection matrix at the stored resolution
                return np.asarray(front, dtype=np.float32)[:3, :3]
        return _intrinsics(emb, h, w)

    def _subtasks(self, ref: str, n: int) -> np.ndarray:
        """Per-frame subtask text (object array, len ``n``) from the raw ``annotations``
        zarr array of ``{"text","start_idx","end_idx"}`` segments (end_idx exclusive;
        clamped to the truncated length; frames outside every segment -> ""). Empty for
        sessions with no annotations (e.g. all of aria)."""
        out = np.full(n, "", dtype=object)
        arr = _read_array(os.path.join(ref, "annotations"))
        if arr is None:
            return out
        for item in arr.tolist():
            try:
                d = json.loads(item.decode() if isinstance(item, (bytes, bytearray)) else item)
                s, e = max(0, int(d.get("start_idx", 0))), min(n, int(d.get("end_idx", n)))
            except Exception:
                continue
            if e > s:
                out[s:e] = d.get("text") or ""
        return out
