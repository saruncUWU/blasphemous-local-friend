"""Optional P0 change score for manual captures.

This is a pre-step for P1. It is recorded in logs but never used to decide
whether to speak or to trigger captures automatically.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps


def frame_change_score(
    previous: Image.Image,
    current: Image.Image,
    thumbnail: tuple[int, int] = (160, 90),
) -> float:
    """Mean absolute grayscale difference in [0, 1].

    0 means identical after a small downscale; 1 means maximally different.
    Downscaling suppresses tiny HUD/particle noise.
    """
    if previous is None:
        raise ValueError("previous frame is required")
    first = ImageOps.grayscale(previous).resize(thumbnail, Image.Resampling.BILINEAR)
    second = ImageOps.grayscale(current).resize(thumbnail, Image.Resampling.BILINEAR)
    diff = np.abs(
        np.asarray(first, dtype=np.float32) - np.asarray(second, dtype=np.float32)
    )
    return float(diff.mean() / 255.0)


def significant_change(
    previous: Image.Image,
    current: Image.Image,
    threshold: float = 0.08,
) -> bool:
    return frame_change_score(previous, current) >= threshold
