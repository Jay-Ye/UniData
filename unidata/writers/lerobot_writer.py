"""Generic LeRobot v3 dataset writer.

Wraps ``LeRobotDataset.create / add_frame / save_episode / finalize`` so that
converters never touch LeRobot internals. Local-only (no ``push_to_hub``).

One writer, two video ``mode``s decided ONCE per dataset (by convert.py's gate):
  - "encode": frames -> streaming SVT-AV1 encoder -> mp4;
  - "copy":   source mp4 copied verbatim (no decode/encode), per-episode files.
Only the video path differs -- rows / parquet / metadata / chunk numbering are
identical, so either mode yields concat-compatible v3 shards.
"""
from __future__ import annotations

import glob
import os
import shutil
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def write_annotation_columns(
    root: str | Path, tables: dict[str, dict[str, int]], ann_cols: dict[str, list]
) -> None:
    """Write interned per-frame annotation indices to ``<field>_index`` columns +
    lookup tables, mirroring lerobot's ``task`` -> ``task_index`` + ``meta/tasks.parquet``.

    ``tables`` maps each field's string -> its (appearance-order) int index; ``ann_cols``
    maps each field to a list of per-episode int arrays of those indices, in episode-save
    order. We write ``meta/<field>.parquet`` (index = the string, ordered by its int index;
    column ``<field>_index``) and append a per-frame ``<field>_index`` int64 column to every
    data parquet -- gathered by each row's global ``index`` so it is robust to data-file
    splits/ordering. aggregate_shards discovers these tables and remaps across shards by value.
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    meta = os.path.join(str(root), "meta")
    for field, tab in tables.items():
        names = [s for s, _ in sorted(tab.items(), key=lambda kv: kv[1])]  # ordered by index
        pd.DataFrame(
            {f"{field}_index": range(len(names))}, index=pd.Index(names, name=field)
        ).to_parquet(os.path.join(meta, f"{field}.parquet"))

    glob_cols = {
        f: (np.concatenate(arrs) if arrs else np.empty(0, np.int64)).astype(np.int64)
        for f, arrs in ann_cols.items()
    }
    for p in sorted(glob.glob(os.path.join(str(root), "data", "chunk-*", "*.parquet"))):
        t = pq.read_table(p)
        idx = t.column("index").to_numpy()  # global frame index of each row
        for field, col in glob_cols.items():
            t = t.append_column(f"{field}_index", pa.array(col[idx], pa.int64()))
        pq.write_table(t, p)


def write_source_column(root: str | Path, sources: list[str | None]) -> None:
    """Append a per-episode ``source`` string column to every meta/episodes
    parquet: the episode's stable id in the RAW dataset (converter.source_id),
    in episode_index order. Episodes with no provenance get ``""`` (keeps the
    column pure-string so shards stay concat-compatible). aggregate_shards'
    merge_episodes_meta passes unknown episode columns through untouched."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    col = np.array(["" if s is None else s for s in sources], dtype=object)
    for p in sorted(glob.glob(os.path.join(str(root), "meta", "episodes",
                                           "chunk-*", "*.parquet"))):
        t = pq.read_table(p)
        idx = t.column("episode_index").to_numpy()
        t = t.append_column("source", pa.array(col[idx], pa.string()))
        pq.write_table(t, p)


def _make_feed_blocking(enc) -> None:
    """Replace StreamingVideoEncoder.feed_frame with a BLOCKING variant.

    Upstream feed_frame drops frames when the encoder queue is full (sensible
    for live robot recording, catastrophic for offline conversion: the video
    ends up shorter than the parquet rows). Here the producer simply waits for
    the encoder, re-checking encoder-thread liveness so a crashed encoder
    raises instead of deadlocking.
    """
    import queue as _q
    import types

    def feed_frame(self, video_key, image):
        if not self._episode_active:
            raise RuntimeError("No active episode. Call start_episode() first.")
        img = image.copy()
        while True:
            thread = self._threads[video_key]
            if not thread.is_alive():
                raise RuntimeError(f"Encoder thread for {video_key} died")
            try:
                self._frame_queues[video_key].put(img, timeout=5.0)
                return
            except _q.Full:
                continue

    enc.feed_frame = types.MethodType(feed_frame, enc)


class LeRobotV3Writer:
    def __init__(
        self,
        repo_id: str,
        root: str | Path,
        fps: int,
        features: dict,
        robot_type: str | None = None,
        *,
        mode: str = "encode",  # "encode" (streaming SVT-AV1) | "copy" (verbatim mp4)
        use_videos: bool = True,
        overwrite: bool = True,
        tolerance_s: float = 1e-4,
        metadata_buffer_size: int = 10,
        encoder_queue_maxsize: int = 128,
        encoder_threads: int | None = None,
        video_files_size_in_mb: int | None = None,
        data_files_size_in_mb: int | None = None,
        annotation_fields: tuple[str, ...] = (),
    ) -> None:
        if mode not in ("encode", "copy"):
            raise ValueError(f"mode must be 'encode' or 'copy', got {mode!r}")
        self.mode = mode
        root = Path(root)
        if overwrite and root.exists():
            shutil.rmtree(root)
        self.root = root

        # Per-frame string annotations (besides ``task``) the converter emits as
        # frame fields. Interned to ints INCREMENTALLY in add_frame (running
        # ``_ann_tables`` string->index), so the shard-wide buffer holds only compact
        # int32 indices (~4 bytes/frame/field) instead of strings -- bounded by frames
        # and #unique values, not by string length. ``_ep_ann`` buffers the current
        # episode; ``_ann_cols`` accumulates per-episode int arrays in save order;
        # both flushed to <field>_index columns + meta/<field>.parquet at finalize.
        self._ann_fields = tuple(annotation_fields)
        self._ann_tables: dict[str, dict[str, int]] = {f: {} for f in self._ann_fields}
        self._ann_cols: dict[str, list] = {f: [] for f in self._ann_fields}
        self._ep_ann: dict[str, list] = {f: [] for f in self._ann_fields}

        # Per-episode provenance (converter.source_id), in save order; written as
        # the ``source`` column of meta/episodes at finalize. Stays empty (no
        # column emitted) when the converter never passes one.
        self._sources: list[str | None] = []

        if mode == "encode":
            self.dataset = LeRobotDataset.create(
                repo_id=repo_id, fps=int(fps), features=features, root=str(root),
                robot_type=robot_type, use_videos=use_videos, tolerance_s=tolerance_s,
                metadata_buffer_size=metadata_buffer_size, streaming_encoding=True,
                encoder_queue_maxsize=encoder_queue_maxsize, encoder_threads=encoder_threads,
            )
            if self.dataset._streaming_encoder is not None:
                _make_feed_blocking(self.dataset._streaming_encoder)
        else:  # copy: verbatim mp4, no encoder; rows-only add_frame
            from unidata.writers.passthrough_writer import PassthroughLeRobotDataset
            self.dataset = PassthroughLeRobotDataset.create(
                repo_id=repo_id, fps=int(fps), features=features, root=str(root),
                robot_type=robot_type, use_videos=use_videos,
            )
            # one episode per video file (pure rename, no O(file) concat-rewrite)
            video_files_size_in_mb = video_files_size_in_mb or 1

        chunk = {k: v for k, v in (("video_files_size_in_mb", video_files_size_in_mb),
                                   ("data_files_size_in_mb", data_files_size_in_mb)) if v is not None}
        if chunk:
            self.dataset.meta.update_chunk_settings(**chunk)

    def add_frame(self, frame: dict) -> None:
        # Pop annotation fields BEFORE lerobot sees the frame (it rejects keys that
        # aren't declared features); intern each to a running int index, stash the int.
        for f in self._ann_fields:
            s = frame.pop(f, "")
            tab = self._ann_tables[f]
            idx = tab.get(s)
            if idx is None:
                idx = len(tab)
                tab[s] = idx
            self._ep_ann[f].append(idx)
        self.dataset.add_frame(frame)

    def save_episode(self, videos: dict | None = None, video_stats: dict | None = None,
                     source: str | None = None) -> None:
        """encode mode: encode the buffered frames. copy mode: copy ``videos``
        (per-camera source mp4) verbatim, with sampled ``video_stats``.
        ``source``: this episode's raw-dataset id (converter.source_id)."""
        if self.mode == "copy":
            self.dataset.save_episode_passthrough(videos, video_stats)
        else:
            self.dataset.save_episode()
        # Commit this episode's per-frame annotation indices (in save order).
        for f in self._ann_fields:
            self._ann_cols[f].append(np.asarray(self._ep_ann[f], dtype=np.int32))
            self._ep_ann[f] = []
        self._sources.append(source)

    def reset_episode(self) -> None:
        """Drop a partially-buffered episode after a mid-episode failure."""
        for f in self._ann_fields:
            self._ep_ann[f] = []
        for name in ("clear_episode_buffer", "_clear_episode_buffer"):
            fn = getattr(self.dataset, name, None)
            if callable(fn):
                fn()
                return
        # Fallback: rebuild the buffer in place.
        if getattr(self.dataset, "episode_buffer", None) is not None and hasattr(
            self.dataset, "create_episode_buffer"
        ):
            self.dataset.episode_buffer = self.dataset.create_episode_buffer()

    def finalize(self) -> None:
        self.dataset.finalize()
        if any(self._ann_cols.values()):
            write_annotation_columns(self.root, self._ann_tables, self._ann_cols)
        if any(s is not None for s in self._sources):
            write_source_column(self.root, self._sources)
