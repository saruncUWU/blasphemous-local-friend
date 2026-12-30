"""Screenshot input: real screen capture, image loading, and VLM sizing."""

from __future__ import annotations

from pathlib import Path

import mss
from PIL import Image, UnidentifiedImageError

Region = tuple[int, int, int, int]


class CaptureError(RuntimeError):
    """A screenshot or image file could not be read."""


def load_image(path: str | Path) -> Image.Image:
    """Load an image file as RGB for offline runs."""
    image_path = Path(path)
    if not image_path.is_file():
        raise CaptureError(f"图片不存在: {image_path}")
    try:
        with Image.open(image_path) as image:
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise CaptureError(f"无法读取图片 {image_path}: {exc}") from exc


def capture_screen(
    monitor: int = 1,
    region: Region | None = None,
) -> Image.Image:
    """Capture a monitor (or a rectangle relative to it) as an RGB image.

    mss uses 1-based monitor indexes: 1 is the primary monitor, 0 is the
    virtual desktop. Borderless-window mode avoids black exclusive-fullscreen
    captures.
    """
    try:
        with mss.mss() as sct:
            if monitor < 1 or monitor >= len(sct.monitors):
                available = max(0, len(sct.monitors) - 1)
                raise CaptureError(
                    f"monitor 索引 {monitor} 无效（可用范围 1..{available}）"
                )
            bounds = sct.monitors[monitor]
            if region is None:
                left = bounds["left"]
                top = bounds["top"]
                width = bounds["width"]
                height = bounds["height"]
            else:
                x, y, width, height = region
                left = bounds["left"] + x
                top = bounds["top"] + y
            shot = sct.grab(
                {"left": left, "top": top, "width": width, "height": height}
            )
            return Image.frombytes("RGB", shot.size, shot.rgb)
    except CaptureError:
        raise
    except Exception as exc:  # mss can raise platform-specific errors
        raise CaptureError(f"截屏失败: {exc}") from exc


def save_image(image: Image.Image, path: str | Path) -> Path:
    """Save a screenshot for local review. Never used for gameplay output."""
    image_path = Path(path)
    try:
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(image_path, format="PNG")
    except OSError as exc:
        raise CaptureError(f"保存截图失败 {image_path}: {exc}") from exc
    return image_path


def resize_to_max_side(image: Image.Image, max_side: int) -> Image.Image:
    """Shrink so the longest side is at most max_side; never upscale."""
    longest = max(image.size)
    if max_side <= 0 or longest <= max_side:
        return image.copy()
    scale = max_side / longest
    size = (
        max(1, round(image.width * scale)),
        max(1, round(image.height * scale)),
    )
    return image.resize(size, Image.Resampling.LANCZOS)
