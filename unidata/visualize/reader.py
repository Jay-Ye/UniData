"""Direct LeRobot v3 episode reader for visualization.

Bypasses ``LeRobotDataset`` on purpose: UniData writes per-frame annotation
columns (``subtask_index`` / ``scene_index`` / ``task_name_index`` + their
``meta/<field>.parquet`` lookup tables) that are NOT declared in ``info.json``
features, so ``LeRobotDataset`` raises a ``CastError`` ("column names don't
match") on our datasets. Here we read the episode's data parquet and decode its
mp4 window(s) directly, and resolve every annotation index back to its string.

One ``LiteEpisode`` = one episode. It decodes the requested cameras (default: all
video features) and ``frame(i)`` yields a dict with each decoded RGB image under
its feature key (plus ``"image"`` = the primary/first camera), every low-dim /
array feature (as float32 numpy, 2-D features reshaped), and the resolved
annotation strings (``task`` / ``subtask`` / ``scene`` / ``skill`` / ...).
"""
from __future__ import annotations

import glob
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

_BACKEND: str | None = None


def _video_backend() -> str:
    """"torchcodec" if it loads, else "pyav" -- warning once on fallback.

    torchcodec is the faster decoder (random-access, batched); pyav is the
    compatibility fallback. If torchcodec can't load (usually missing FFmpeg
    shared libs), we warn so the slower path isn't silent."""
    global _BACKEND
    if _BACKEND is None:
        try:
            import torchcodec  # noqa: F401
            _BACKEND = "torchcodec"
        except Exception as e:
            _BACKEND = "pyav"
            warnings.warn(
                f"torchcodec unavailable ({type(e).__name__}: {e}); decoding via pyav "
                f"(slower). Install a matching system FFmpeg so torchcodec can load.",
                RuntimeWarning, stacklevel=2)
    return _BACKEND


def _arr(v) -> np.ndarray:
    """Parquet cell -> float32 numpy. 2-D Array features come back as an object
    array of row-arrays (ragged-looking but rectangular) -> stack to (R, C)."""
    a = np.asarray(v)
    if a.dtype == object:
        return np.stack([np.asarray(x, np.float32) for x in v])
    return a.astype(np.float32)


class LiteEpisode:
    def __init__(self, root: str | Path, ep: int, cameras: list[str] | None = None,
                 max_frames: int | None = None) -> None:
        self.root = Path(root)
        self.ep = int(ep)
        info = json.loads((self.root / "meta" / "info.json").read_text())
        self.fps = int(info["fps"])
        self.features = info["features"]
        self.video_keys = [k for k, f in self.features.items() if f["dtype"] == "video"]
        # per-dim names of each low-dim feature (for slicing state/action by leaf)
        self.names = {k: f.get("names") for k, f in self.features.items()}

        emeta = self._episode_meta(self.ep)
        self.length = int(emeta["length"])
        self.cap = min(self.length, max_frames) if max_frames else self.length

        dpath = self.root / info["data_path"].format(
            chunk_index=int(emeta["data/chunk_index"]), file_index=int(emeta["data/file_index"]))
        df = pq.read_table(dpath).to_pandas()
        self.df = df[df["episode_index"] == self.ep].sort_values("frame_index").reset_index(drop=True)

        self.ann = self._load_annotations()  # field -> (index_col, {int: str})

        # Decode the requested cameras (default: all). Each has its own window
        # (from/to_timestamp) inside a possibly-concatenated mp4.
        want = [k for k in (cameras or self.video_keys) if k in self.video_keys]
        if not want:
            want = self.video_keys[:1]
        self.frames: dict[str, list[np.ndarray]] = {}
        for vk in want:
            vpath = self.root / info["video_path"].format(
                video_key=vk, chunk_index=int(emeta[f"videos/{vk}/chunk_index"]),
                file_index=int(emeta[f"videos/{vk}/file_index"]))
            self.frames[vk] = self._decode(
                vpath, float(emeta[f"videos/{vk}/from_timestamp"]),
                float(emeta[f"videos/{vk}/to_timestamp"]), self.cap)
        self.primary = want[0]

    # ------------------------------------------------------------------ meta
    def _episode_meta(self, ep: int) -> pd.Series:
        for p in sorted(glob.glob(str(self.root / "meta/episodes/**/*.parquet"), recursive=True)):
            t = pd.read_parquet(p)
            hit = t[t["episode_index"] == ep]
            if len(hit):
                return hit.iloc[0]
        raise SystemExit(f"episode {ep} not found in {self.root}/meta/episodes")

    def _load_annotations(self) -> dict:
        """Every meta/<field>.parquet -> {field: (index_col_name, {int_index: string})}.
        Written by lerobot_writer as index=<string>, column=<field>_index; tasks.parquet
        is the same shape with column ``task_index``."""
        maps = {}
        for p in sorted(glob.glob(str(self.root / "meta" / "*.parquet"))):
            name = Path(p).stem
            field = "task" if name == "tasks" else name
            col = "task_index" if name == "tasks" else f"{name}_index"
            df = pd.read_parquet(p)
            if col in df.columns:
                maps[field] = (col, {int(i): str(s) for s, i in zip(df.index, df[col])})
        return maps

    # ----------------------------------------------------------------- video
    def _decode(self, path: Path, t0: float, t1: float, n: int) -> list[np.ndarray]:
        """Decode up to ``n`` frames in the window [t0, t1) -- this episode's slice
        inside a (possibly concatenated) mp4. Prefers torchcodec; falls back to pyav."""
        if _video_backend() == "torchcodec":
            try:
                return self._decode_torchcodec(path, t0, t1, n)
            except Exception as e:
                warnings.warn(f"torchcodec decode failed on {path.name} ({e}); using pyav",
                              RuntimeWarning, stacklevel=2)
        return self._decode_pyav(path, t0, t1, n)

    def _decode_torchcodec(self, path: Path, t0: float, t1: float, n: int) -> list[np.ndarray]:
        from torchcodec.decoders import VideoDecoder

        dec = VideoDecoder(str(path))
        # torchcodec's get_frames_played_in_range returns frames whose DISPLAY WINDOW
        # intersects [start, stop). Two float hazards at concatenated-file boundaries:
        #  - t0 (from episodes-meta cumulative offsets) can sit 1 ULP BELOW the true
        #    first-frame PTS -> it falls inside the PREVIOUS frame's window and the
        #    whole episode comes back shifted by one frame. Nudge start to the MIDDLE
        #    of the intended first frame's window (+0.45/fps): robust to +-ULP.
        #  - t1 can overshoot end_stream_seconds by float noise (last episode of a
        #    file); torchcodec rejects stop > end. Cap half a frame below the end --
        #    still inside the last frame's window, so no frame is dropped.
        half = 0.5 / self.fps if self.fps else 1e-3
        end = float(dec.metadata.end_stream_seconds)
        start = min(max(t0, 0.0) + 0.9 * half, end - half)
        stop = min(t1, t0 + (n + 0.5) / self.fps, end - half)  # also caps decode to frames we keep
        if stop <= start:
            stop = end - half
        batch = dec.get_frames_played_in_range(start, stop)
        data = batch.data  # (T, C, H, W) uint8
        return [data[k].permute(1, 2, 0).contiguous().numpy() for k in range(min(len(data), n))]

    def _decode_pyav(self, path: Path, t0: float, t1: float, n: int) -> list[np.ndarray]:
        """Seek to the keyframe at/just-before t0, then walk to t1."""
        import av

        frames: list[np.ndarray] = []
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            c.seek(int(round(t0 / float(s.time_base))), stream=s, backward=True, any_frame=False)
            for fr in c.decode(video=0):
                if fr.time is None or fr.time < t0 - 1e-4:
                    continue
                if fr.time >= t1 - 1e-4 or len(frames) >= n:
                    break
                frames.append(fr.to_ndarray(format="rgb24"))
        return frames

    # ------------------------------------------------------------------ rows
    def __len__(self) -> int:
        return min(self.cap, len(self.frames[self.primary]), len(self.df))

    def frame(self, i: int) -> dict:
        row = self.df.iloc[i]
        out: dict = {vk: frs[i] for vk, frs in self.frames.items() if i < len(frs)}
        out["image"] = self.frames[self.primary][i]
        for k in self.features:
            if self.features[k]["dtype"] != "video" and k in row:
                out[k] = _arr(row[k])
        for field, (col, m) in self.ann.items():
            if col in row:
                out[field] = m.get(int(row[col]), "")
        out["timestamp"] = float(row["timestamp"]) if "timestamp" in row else i / self.fps
        return out
