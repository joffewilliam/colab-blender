"""Unit tests for `colab_blender.render`."""

from __future__ import annotations

import json
import struct
import tarfile
import zlib
from pathlib import Path

import pytest

from colab_blender.render import (
    RenderConfig,
    ShotSpec,
    build_pending_chunks,
    load_manifest,
    parse_frames_spec,
    run_render,
)


def _valid_png_bytes(width: int = 32, height: int = 16) -> bytes:
    sig = b"\x89PNG\r\n\x1a\n"

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = (b"\x00" + bytes((90, 140, 200)) * width) * height
    idat = zlib.compress(raw, level=0)
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def test_parse_frames_spec():
    assert parse_frames_spec("5") == [5]
    assert parse_frames_spec("1..5") == [1, 2, 3, 4, 5]
    assert parse_frames_spec("1-5") == [1, 2, 3, 4, 5]
    assert parse_frames_spec("1..9:2") == [1, 3, 5, 7, 9]
    assert parse_frames_spec("10,1..3,10") == [1, 2, 3, 10]
    assert parse_frames_spec([10, 12]) == [10, 11, 12]
    with pytest.raises(ValueError):
        parse_frames_spec("10..5")
    with pytest.raises(ValueError):
        parse_frames_spec("1..10:0")


def test_load_manifest(tmp_path):
    (tmp_path / "scenes").mkdir()
    blend = tmp_path / "scenes" / "a.blend"
    blend.write_bytes(b"BLENDER")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "shots": [
                    {
                        "id": "s1",
                        "blend": "scenes/a.blend",
                        "frames": "1..6:2",
                        "out_subdir": "s1",
                        "samples": 32,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    shots = load_manifest(manifest)
    assert len(shots) == 1
    assert shots[0].shot_id == "s1"
    assert shots[0].frames == [1, 3, 5]
    assert shots[0].blend_path == blend.resolve()
    assert shots[0].samples == 32


def test_build_pending_chunks_skips_valid_frames_only(tmp_path):
    out = tmp_path / "renders"
    out.mkdir()
    (out / "frame_0001.png").write_bytes(_valid_png_bytes(32, 16))
    (out / "frame_0002.png").write_bytes(b"corrupted")  # must be re-rendered

    shot = ShotSpec(shot_id="s1", frames=[1, 2, 3, 4], blend_path=tmp_path / "s.blend")
    chunks = build_pending_chunks([shot], out, chunk_size=2, image_format="PNG", expected_size=(32, 16))
    assert [c["frames"] for c in chunks] == [[2, 3], [4]]


class _FakeRenderSession:
    """In-memory stand-in for `ColabSession` that produces valid PNG tars and tracks stop()."""

    def __init__(self, name: str, *, fail_once_job: str | None = None):
        self.name = name
        self.gpu: str | None = None
        self.alive = False
        self.reused = False
        self.stopped = 0
        self.uploaded: list[str] = []
        self.fail_once_job = fail_once_job
        self._failed_once = False
        self._jobs: dict[str, list[int]] = {}
        self._tars: dict[str, bytes] = {}

    def acquire(self, gpus, **_kwargs):
        self.gpu = gpus[0]
        self.alive = True
        return True

    def stop(self, **_kwargs):
        self.alive = False
        self.stopped += 1
        return 0

    def exists(self):
        return self.alive

    def upload_file(self, local_path, remote_path, **_kwargs):
        self.uploaded.append(remote_path)

    def shell(self, _cmd, **_kwargs):
        return 0, ""

    def exec_python(self, code, *, env=None, timeout=600):
        env = env or {}
        if "setup()" in code:
            payload = {"blender": "Blender 5.2.0", "gpu": "NVIDIA L4", "devices": ["DEVICES OPTIX ['L4']"], "seconds": 1.0}
            return 0, "CB_SETUP_OK " + json.dumps(payload)
        if "start()" in code:
            spec = json.loads(env["CB_JOB_SPEC"])
            self._jobs[spec["job"]] = spec["frames"]
            return 0, "CB_STARTED " + json.dumps({"job": spec["job"], "pids": [1234]})
        if "status()" in code:
            job = env["CB_JOB"]
            frames = self._jobs[job]
            if self.fail_once_job == job and not self._failed_once:
                self._failed_once = True
                return 0, "CB_STATUS " + json.dumps({"job": job, "known": True, "running": False, "rc": 1, "frames": [], "tail": ["Error: transient"]})
            return 0, "CB_STATUS " + json.dumps({"job": job, "known": True, "running": False, "rc": 0, "frames": frames, "tail": []})
        if "log_tail()" in code:
            return 0, "CB_LOG " + json.dumps(["simulated error"])
        if "pack()" in code:
            job = env["CB_JOB"]
            frames = self._jobs[job]
            tar_name = f"/content/cb_pack_{job}.tar"
            self._tars[tar_name] = frames  # type: ignore[assignment]
            return 0, "CB_PACKED " + json.dumps({"job": job, "tar": tar_name, "count": len(frames), "bytes": 100})
        if "cleanup()" in code:
            return 0, f"CB_CLEANED {env['CB_JOB']}"
        raise AssertionError(f"Unexpected exec_python: {code}")

    def download_file(self, remote_path, local_path, **_kwargs):
        frames = self._tars[remote_path]
        png = _valid_png_bytes(32, 16)
        with tarfile.open(local_path, "w") as tf:
            for fr in frames:
                info = tarfile.TarInfo(f"frame_{fr:04d}.png")
                info.size = len(png)
                import io
                tf.addfile(info, io.BytesIO(png))


def test_run_render_end_to_end_retries_and_always_stops(tmp_path):
    blend = tmp_path / "demo.blend"
    blend.write_bytes(b"BLENDER_FAKE")
    out_dir = tmp_path / "out"

    sessions: list[_FakeRenderSession] = []

    def factory(name: str):
        s = _FakeRenderSession(name, fail_once_job="demo_0001_0002")
        sessions.append(s)
        return s

    cfg = RenderConfig(
        shots=[ShotSpec(shot_id="demo", blend_path=blend, frames=[1, 2, 3, 4])],
        out_dir=out_dir,
        gpus=["L4"],
        workers=1,
        chunk_size=2,
        res_x=32,
        res_y=16,
        poll_s=0.01,
    )
    summary = run_render(cfg, session_factory=factory, log_fn=lambda _m: None)
    assert summary["missing_frames"] == 0
    for fr in (1, 2, 3, 4):
        assert (out_dir / f"frame_{fr:04d}.png").is_file()
    assert (out_dir / "render_summary.json").is_file()
    assert len(sessions) == 1
    assert sessions[0].stopped == 1
    assert sessions[0].alive is False
