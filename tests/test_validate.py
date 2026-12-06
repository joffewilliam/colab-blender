"""Unit tests for `colab_blender.validate`."""

from __future__ import annotations

import struct
import zlib

import pytest

from colab_blender.validate import check_frame_file


def _make_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Create a valid minimal RGB PNG with zero external dependencies."""
    sig = b"\x89PNG\r\n\x1a\n"

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    idat = zlib.compress(raw, level=0)  # uncompressed so file exceeds min_bytes
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def test_valid_png_passes(tmp_path):
    p = tmp_path / "frame_0001.png"
    p.write_bytes(_make_png(32, 16, (80, 120, 160)))
    assert check_frame_file(p, expected_size=(32, 16)) is None


def test_wrong_resolution_fails(tmp_path):
    p = tmp_path / "frame_0001.png"
    p.write_bytes(_make_png(32, 16, (80, 120, 160)))
    err = check_frame_file(p, expected_size=(64, 64))
    assert err is not None
    assert "size" in err


def test_blank_png_fails_when_pillow_installed(tmp_path):
    pytest.importorskip("PIL")
    p = tmp_path / "frame_0001.png"
    p.write_bytes(_make_png(32, 16, (0, 0, 0)))
    err = check_frame_file(p, expected_size=(32, 16), check_non_blank=True)
    assert err == "blank (all black)"
    assert check_frame_file(p, expected_size=(32, 16), check_non_blank=False) is None


def test_corrupt_signature_and_tiny_file_fail(tmp_path):
    tiny = tmp_path / "tiny.png"
    tiny.write_bytes(b"short")
    assert "too small" in (check_frame_file(tiny) or "")

    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a png" * 100)
    assert "invalid PNG" in (check_frame_file(bad) or "")

    exr = tmp_path / "frame_0001.exr"
    exr.write_bytes(b"\x76\x2f\x31\x01" + b"\x00" * 1024)
    assert check_frame_file(exr) is None
