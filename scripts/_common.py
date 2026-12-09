"""Shared bootstrap for the scripts: make ``unidata`` importable without an install.

Conversion is faithful to the raw data and the LeRobot v3 format. Mapping features
to state / action / vision modalities is left to the training code, which can
derive it from the per-dim ``names`` in ``meta/info.json``."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


# --- dataset registry (single source of truth for every conversion lane) -----

# key -> (module path, class name)
CONV = {
    "egodex":           ("unidata.converters.egodex",           "EgoDexConverter"),
    "egoverse":         ("unidata.converters.egoverse",         "EgoVerseConverter"),
    "agibotworld":      ("unidata.converters.agibotworld",      "AgiBotWorldConverter"),
    "humanoideveryday": ("unidata.converters.humanoideveryday", "HumanoidEverydayConverter"),
}

def make_converter(key: str):
    """Instantiate the converter registered under ``key``."""
    mod, cls = CONV[key]
    return getattr(importlib.import_module(mod), cls)()


def parse_dataset_key(key: str) -> tuple:
    """Split a dataset key into ``(base, subset)``. ``"egoverse"`` -> ``("egoverse",
    None)``; ``"egoverse_mecka"`` -> ``("egoverse", "mecka")``. The subset is
    validated by the converter (``set_subset``), not here."""
    if key in CONV:
        return key, None
    base, sep, subset = key.partition("_")
    if sep and base in CONV:
        return base, subset
    raise SystemExit(f"unknown dataset {key!r} (datasets: {sorted(CONV)}; "
                     f"use <dataset> or <dataset>_<subset>)")


def supports_passthrough(conv) -> bool:
    """Whether ``conv`` can do verbatim mp4 copy. Passthrough needs real source
    videos to copy plus a row iterator capped to the video length
    (``video_sources`` + ``iter_rows``). Datasets whose frames are born as
    arrays/blobs (egoverse, humanoideveryday, ...) expose neither, so they can
    only re-encode -- this is a property of the data, not a config switch."""
    return hasattr(conv, "video_sources") and hasattr(conv, "iter_rows")


def add_repo_to_path() -> None:
    """Put the repo root on ``sys.path`` so ``import unidata`` works whether or
    not ``pip install -e .`` was run. Child processes inherit this (fork)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
