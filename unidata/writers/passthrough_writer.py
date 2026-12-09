"""Passthrough LeRobot v3 writer: episode videos are COPIED from the source
dataset (no decode, no PNG staging, no re-encode) -- the trick from
any4lerobot's AgiBot converter (`agibot2lerobot/agibot_h5.py`).

Applicable when the raw dataset already ships one mp4 per episode per camera
(AgiBotWorld, EgoDex). The non-video features still flow through ``add_frame``
per frame (state/action/calibration/per-frame task), so language stays
frame-accurate; only the pixel path is bypassed.

Chunking: ``video_files_size_in_mb`` is forced tiny so every episode lands in
its OWN video file via a pure rename -- ``concatenate_video_files`` (which
rewrites the whole growing chunk file on every append) is never hit.

Image stats: since no frames flow through the writer, per-episode video stats
are computed by SAMPLED decode of the source mp4 (a handful of frames), in the
same format lerobot's streaming encoder produces.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from lerobot.datasets.compute_stats import compute_episode_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import validate_episode_buffer, validate_frame


def probe_video(path: str | Path) -> dict | None:
    """Container-level probe (no decode): frames / fps / resolution / codec."""
    import av

    try:
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            rate = s.average_rate or s.guessed_rate
            n = s.frames
            if (not n) and s.duration and rate and s.time_base:
                n = int(round(float(s.duration * s.time_base) * float(rate)))
            return {
                "frames": int(n or 0),
                "fps": float(rate) if rate else 0.0,
                "width": int(s.codec_context.width),
                "height": int(s.codec_context.height),
                "codec": s.codec_context.name,
                "pix_fmt": s.codec_context.pix_fmt,
            }
    except Exception:
        return None


def probe_keyframe_interval(path: str | Path, max_packets: int = 120) -> int | None:
    """Max keyframe gap over the first ``max_packets`` packets (demux only, no
    decode). A copied video keeps its packet structure verbatim, so this is
    what decides random-access cost at training time. Returns ``max_packets``
    when no second keyframe shows up (lower bound, fails any sane threshold);
    None when unreadable."""
    import av

    try:
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            kf, n = [], 0
            for pkt in c.demux(s):
                if pkt.dts is None:
                    continue
                if pkt.is_keyframe:
                    kf.append(n)
                n += 1
                if n >= max_packets:
                    break
    except Exception:
        return None
    if not kf:
        return None
    gaps = [b - a for a, b in zip(kf, kf[1:])]
    return max(gaps) if gaps else max_packets


def sampled_video_stats(path: str | Path, n_samples: int = 8) -> dict | None:
    """Per-channel stats from ``n_samples`` frames spread across the video.

    Output matches lerobot's episode-stats format for video features: float
    arrays in [0,1] shaped (3,1,1) plus a count. Seeks to spread points; falls
    back to sequentially decoding the first frames if seeking fails.
    """
    import av

    frames: list[np.ndarray] = []
    try:
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            if s.duration:
                for i in range(n_samples):
                    ts = int(s.duration * (i + 0.5) / n_samples)
                    try:
                        c.seek(ts, stream=s, backward=True, any_frame=False)
                        frame = next(c.decode(video=0), None)
                    except Exception:
                        frame = None
                    if frame is not None:
                        frames.append(frame.to_ndarray(format="rgb24"))
            if not frames:  # no duration metadata / seeks failed
                c.seek(0)
                for frame in c.decode(video=0):
                    frames.append(frame.to_ndarray(format="rgb24"))
                    if len(frames) >= n_samples:
                        break
    except Exception:
        return None
    if not frames:
        return None
    arr = np.stack(frames).astype(np.float32) / 255.0  # (N,H,W,3)
    flat = arr.reshape(-1, arr.shape[-1])

    def _c(v: np.ndarray) -> np.ndarray:
        return v.astype(np.float32).reshape(3, 1, 1)

    return {
        "min": _c(flat.min(0)),
        "max": _c(flat.max(0)),
        "mean": _c(flat.mean(0)),
        "std": _c(flat.std(0)),
        "count": np.array([len(frames)]),
    }


class PassthroughLeRobotDataset(LeRobotDataset):
    """``add_frame`` takes only non-video features; ``save_episode_passthrough``
    copies the per-camera source mp4 as the episode video."""

    def add_frame(self, frame: dict) -> None:
        for name in frame:
            if isinstance(frame[name], torch.Tensor):
                frame[name] = frame[name].numpy()
        non_video = {
            k: v for k, v in self.features.items() if v["dtype"] not in ("video", "image")
        }
        validate_frame(frame, non_video)

        if self.episode_buffer is None:
            self.episode_buffer = self.create_episode_buffer()

        frame_index = self.episode_buffer["size"]
        timestamp = frame.pop("timestamp") if "timestamp" in frame else frame_index / self.fps
        self.episode_buffer["frame_index"].append(frame_index)
        self.episode_buffer["timestamp"].append(timestamp)
        self.episode_buffer["task"].append(frame.pop("task"))

        for key in frame:
            if key not in self.features:
                raise ValueError(f"'{key}' not in features")
            self.episode_buffer[key].append(frame[key])
        for key in self.meta.video_keys:
            self.episode_buffer[key].append(None)  # placeholder; not stored in parquet

        self.episode_buffer["size"] += 1

    def save_episode_passthrough(
        self, videos: dict[str, str | Path], video_stats: dict[str, dict] | None = None
    ) -> None:
        """Mirror of ``LeRobotDataset.save_episode`` with the encode step replaced
        by a copy of the source file into ``_save_episode_video(temp_path=...)``."""
        episode_buffer = self.episode_buffer
        validate_episode_buffer(episode_buffer, self.meta.total_episodes, self.features)

        episode_length = episode_buffer.pop("size")
        tasks = episode_buffer.pop("task")
        episode_tasks = list(dict.fromkeys(tasks))  # unique, order-preserving
        episode_index = episode_buffer["episode_index"]

        episode_buffer["index"] = np.arange(
            self.meta.total_frames, self.meta.total_frames + episode_length
        )
        episode_buffer["episode_index"] = np.full((episode_length,), episode_index)
        self.meta.save_episode_tasks(episode_tasks)
        episode_buffer["task_index"] = np.array(
            [self.meta.get_task_index(t) for t in tasks]
        )

        for key, ft in self.features.items():
            if key in ("index", "episode_index", "task_index") or ft["dtype"] in ("image", "video"):
                continue
            episode_buffer[key] = np.stack(episode_buffer[key])

        non_video_buffer = {
            k: v
            for k, v in episode_buffer.items()
            if self.features.get(k, {}).get("dtype") != "video"
        }
        non_video_features = {k: v for k, v in self.features.items() if v["dtype"] != "video"}
        ep_stats = compute_episode_stats(non_video_buffer, non_video_features)
        if video_stats:
            ep_stats.update(video_stats)

        ep_metadata = self._save_episode_data(episode_buffer)
        for video_key in self.meta.video_keys:
            src = Path(videos[video_key])
            tmp = Path(tempfile.mkdtemp(dir=self.root)) / f"{video_key}_{episode_index:06d}.mp4"
            shutil.copy2(src, tmp)
            ep_metadata.update(
                self._save_episode_video(video_key, episode_index, temp_path=tmp)
            )

        self.meta.save_episode(episode_index, episode_length, episode_tasks, ep_stats, ep_metadata)
        self.episode_buffer = self.create_episode_buffer()


class PassthroughV3Writer:
    """``LeRobotV3Writer`` counterpart for passthrough conversions."""

    def __init__(
        self,
        repo_id: str,
        root: str | Path,
        fps: int,
        features: dict,
        robot_type: str | None = None,
        overwrite: bool = True,
        video_files_size_in_mb: int = 1,
    ) -> None:
        root = Path(root)
        if overwrite and root.exists():
            shutil.rmtree(root)
        self.root = root
        self.dataset = PassthroughLeRobotDataset.create(
            repo_id=repo_id,
            fps=int(fps),
            features=features,
            root=str(root),
            robot_type=robot_type,
            use_videos=True,
        )
        # One source episode -> one output video file (pure rename of the temp
        # copy): every episode trips the "file would exceed the limit" check, so
        # the O(file_size) concat-rewrite path is never taken.
        self.dataset.meta.update_chunk_settings(video_files_size_in_mb=video_files_size_in_mb)

    def add_frame(self, frame: dict) -> None:
        self.dataset.add_frame(frame)

    def save_episode(self, videos: dict, video_stats: dict | None = None) -> None:
        self.dataset.save_episode_passthrough(videos, video_stats)

    def reset_episode(self) -> None:
        self.dataset.clear_episode_buffer(delete_images=False)

    def finalize(self) -> None:
        self.dataset.finalize()
