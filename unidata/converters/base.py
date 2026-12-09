"""Base converter interface.

A converter only has to know how to read its raw dataset: it implements three
methods (``discover`` / ``dataset_info`` / ``iter_frames``). The sharded driver in
``scripts/parallel_convert.py`` handles all LeRobot v3 writing, per-episode error
isolation, and sharding.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterator


@dataclass
class DatasetInfo:
    fps: int
    robot_type: str
    features: dict  # LeRobot feature spec (without the auto-added columns)


class BaseConverter(ABC):
    name: str = "unidata"

    # Optional named subsets. A dataset that must be split into homogeneous
    # sub-datasets (e.g. EgoVerse by embodiment/resolution) declares them here as
    # ``{subset_name: filter_spec}``; ``discover`` honours ``self.subset`` when set.
    # The dispatcher reaches a subset via the dataset key ``<name>_<subset>``.
    SUBSETS: dict[str, Any] = {}
    subset: str | None = None

    # Per-frame string annotation fields BESIDES ``task`` that should be interned to
    # a ``<field>_index`` int column + ``meta/<field>.parquet`` lookup (exactly like
    # lerobot's task/task_index/tasks.parquet). Empty for converters with no extra annotations.
    ANNOTATION_FIELDS: tuple[str, ...] = ()

    # Raw dataset root, injected by the sharded driver (parallel_convert._worker)
    # so ``source_id`` can express path-refs relative to it. None outside the
    # driver (discover() receives raw_root explicitly and must not rely on this).
    raw_root: str | None = None

    # Frozen schema from dataset_info, injected by the driver BEFORE iter_frames.
    # dataset_info only peeks at one episode, so iter_frames can use this to verify
    # each episode actually conforms (resolution/fps/dims) instead of assuming the
    # whole dataset matches episode 0. None until set (validation then no-ops).
    _expected_features: dict | None = None
    _expected_fps: int | None = None

    def set_expected_schema(self, features: dict, fps: int | None = None) -> None:
        """Record the authoritative DatasetInfo schema for per-episode validation
        inside iter_frames. The sharded driver (parallel_convert) calls this once
        before iterating."""
        self._expected_features = features
        self._expected_fps = fps

    def set_subset(self, name: str | None) -> None:
        """Select a named subset (validated against ``SUBSETS``); ``None`` = whole
        dataset. Set before ``discover`` so it can filter refs accordingly."""
        if name is not None and name not in self.SUBSETS:
            raise SystemExit(
                f"{type(self).__name__}: unknown subset {name!r} "
                f"(available: {sorted(self.SUBSETS) or 'none'})")
        self.subset = name

    def source_id(self, ref: Any) -> str | None:
        """Stable identifier of ``ref``'s episode in the RAW dataset (e.g. its
        directory relative to the raw root, ``"<task_id>/<episode_id>"`` for
        AgiBot). Stored per episode as the ``source`` column of meta/episodes so
        every converted episode maps back to its origin. ``None`` (the default)
        = converter provides no provenance; the column is then omitted."""
        return None

    def _rel_source(self, path: str) -> str:
        """Helper for converters whose ref IS a raw path: the path relative to
        ``raw_root`` (a machine-independent id), or the bare path when the
        driver did not inject raw_root."""
        import os

        return os.path.relpath(path, self.raw_root) if self.raw_root else path

    @abstractmethod
    def discover(self, raw_root: str) -> list[Any]:
        """Return a deterministic (sorted) list of episode references."""

    @abstractmethod
    def dataset_info(self, refs: list[Any]) -> DatasetInfo:
        """Build the LeRobot feature schema + fps + robot_type.

        May peek at one episode to determine resolution / vector dims.
        """

    @abstractmethod
    def iter_frames(self, ref: Any) -> Iterator[dict]:
        """Yield per-frame dicts. Each frame MUST include a ``"task"`` string
        and one entry per declared feature key."""
