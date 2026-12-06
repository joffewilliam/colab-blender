"""Local verification checks for rendered frames downloaded from Colab."""

from __future__ import annotations

import struct
from pathlib import Path

_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_JPEG_SIG = b"\xff\xd8"
_EXR_SIG = b"\x76\x2f\x31\x01"


def _png_dimensions(header: bytes) -> tuple[int, int] | None:
    """Parse width and height from a PNG IHDR chunk without Pillow."""
    if len(header) < 24 or header[:8] != _PNG_SIG or header[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def check_frame_file(
    path: str | Path,
    *,
    expected_size: tuple[int, int] | None = None,
    check_non_blank: bool = True,
    min_bytes: int = 512,
) -> str | None:
    """Validate a downloaded frame file.

    Returns `None` when the frame passes every check, or a short reason string when
    it fails. Uses Pillow for full pixel decode and blank detection when available,
    and falls back to magic-byte and PNG IHDR checks when Pillow is not installed.
    """
    p = Path(path)
    if not p.is_file():
        return "file missing"
    size = p.stat().st_size
    if size < min_bytes:
        return f"file too small ({size} bytes)"

    with open(p, "rb") as fh:
        header = fh.read(32)

    suffix = p.suffix.lower()
    if suffix == ".png":
        if not header.startswith(_PNG_SIG):
            return "invalid PNG signature"
    elif suffix in (".jpg", ".jpeg"):
        if not header.startswith(_JPEG_SIG):
            return "invalid JPEG signature"
    elif suffix == ".exr":
        if not header.startswith(_EXR_SIG):
            return "invalid EXR signature"
        return None

    try:
        from PIL import Image, ImageStat  # type: ignore[import-not-found]
    except ImportError:
        if suffix == ".png" and expected_size is not None:
            dims = _png_dimensions(header)
            if dims is None:
                return "unreadable PNG header"
            if dims != expected_size:
                return f"size {dims}, expected {expected_size}"
        return None

    try:
        with Image.open(p) as im:
            im.load()
            if expected_size is not None and im.size != expected_size:
                return f"size {im.size}, expected {expected_size}"
            if check_non_blank:
                stat = ImageStat.Stat(im.convert("L"))
                if stat.extrema[0][1] <= 2:
                    return "blank (all black)"
    except Exception as exc:  # noqa: BLE001
        return f"unreadable image: {exc}"
    return None
