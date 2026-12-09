"""Shared raw-reading helpers used by converters."""
from __future__ import annotations

import numpy as np


def read_rgb(path: str) -> np.ndarray:
    """Read an image file as HxWx3 uint8 RGB."""
    from PIL import Image

    with open(path, "rb") as f:
        return np.array(Image.open(f).convert("RGB"))
