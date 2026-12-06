"""Unit tests for `colab_blender.run_script`."""

from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from colab_blender.run_script import (
    ExecConfig,
    _safe_extract_tgz,
    pack_exec_archive,
    pack_extension_dir,
    run_exec,
)


def test_pack_exec_archive_includes_inputs_scripts_and_blocks_escape(tmp_path):
    proj = tmp_path / "proj"
    (proj / "scripts" / "__pycache__").mkdir(parents=True)
    (proj / "scripts" / "build.py").write_text("print('hi')\n", encoding="utf-8")
    (proj / "scripts" / "__pycache__" / "build.cpython-312.pyc").write_bytes(b"pyc")
    (proj / "assets").mkdir()
    (proj / "assets" / "mesh.glb").write_bytes(b"glb")
    outside = tmp_path / "outside.txt"
    outside.write_text("extra", encoding="utf-8")

    archive = tmp_path / "in.tgz"
    count = pack_exec_archive(
        archive,
        project_root=proj,
        runs=["scripts/build.py --fast"],
        inputs=["assets"],
        extras=[(outside, "extra/note.txt")],
    )
    assert count == 3
    with tarfile.open(archive, "r:gz") as tf:
        names = set(tf.getnames())
    assert "cb_project/scripts/build.py" in names
    assert "cb_project/assets/mesh.glb" in names
    assert "cb_project/extra/note.txt" in names
    assert "cb_runs.txt" in names
    assert "cb_job.sh" in names
    assert not any("__pycache__" in n for n in names)

    with pytest.raises(ValueError, match="escapes project root"):
        pack_exec_archive(
            tmp_path / "bad.tgz",
            project_root=proj,
            runs=["../outside.txt"],
            inputs=[],
            extras=[],
        )


def test_pack_extension_dir_skips_pycache(tmp_path):
    ext = tmp_path / "my_ext"
    (ext / "__pycache__").mkdir(parents=True)
    (ext / "blender_manifest.toml").write_text("id = 'my_ext'\n", encoding="utf-8")
    (ext / "__pycache__" / "a.pyc").write_bytes(b"0")
    out_zip = tmp_path / "ext.zip"
    name = pack_extension_dir(ext, out_zip)
    assert name == "my_ext"
    with zipfile.ZipFile(out_zip) as zf:
        assert zf.namelist() == ["blender_manifest.toml"]


def test_safe_extract_tgz_blocks_traversal(tmp_path):
    bad = tmp_path / "evil.tgz"
    with tarfile.open(bad, "w:gz") as tf:
        info = tarfile.TarInfo("../escape.txt")
        data = b"nope"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="unsafe archive member"):
        _safe_extract_tgz(bad, tmp_path / "dest")


class _FakeExecSession:
    def __init__(self, name: str, *, fail_status: bool = False):
        self.name = name
        self.gpu: str | None = None
        self.alive = False
        self.stopped = 0
        self.fail_status = fail_status

    def acquire(self, gpus, **_kwargs):
        self.gpu = gpus[0]
        self.alive = True
        return True

    def stop(self, **_kwargs):
        self.alive = False
        self.stopped += 1
        return 0

    def upload_file(self, _local, _remote, **_kwargs):
        return None

    def shell(self, cmd, **_kwargs):
        if "blender_path" in cmd:
            return 0, "Blender 5.2.0\n8\nNVIDIA L4"
        if "echo STARTED" in cmd:
            return 0, "STARTED"
        if "cat /content/cb_out/final" in cmd:
            st = "failed" if self.fail_status else "done"
            return 0, f"{st}\n1 scripts/build.py"
        return 0, ""

    def download_file(self, _remote, local_path, **_kwargs):
        files_buf = io.BytesIO()
        with tarfile.open(fileobj=files_buf, mode="w:gz") as f_tar:
            data = b"built-asset"
            info = tarfile.TarInfo("out/model.glb")
            info.size = len(data)
            f_tar.addfile(info, io.BytesIO(data))
        files_bytes = files_buf.getvalue()

        with tarfile.open(local_path, "w:gz") as out_tar:
            for arc, data in (
                ("cb_out/runs.log", b"RUN 1 scripts/build.py\nEND 1 rc=0 seconds=2\n"),
                ("cb_out/logs/1-build.log", b"DEMO_OK\n"),
                ("cb_out_files.tgz", files_bytes),
            ):
                info = tarfile.TarInfo(arc)
                info.size = len(data)
                out_tar.addfile(info, io.BytesIO(data))


def test_run_exec_applies_outputs_and_stops_session(tmp_path):
    proj = tmp_path / "proj"
    (proj / "scripts").mkdir(parents=True)
    (proj / "scripts" / "build.py").write_text("print('ok')\n", encoding="utf-8")

    sess_holder: list[_FakeExecSession] = []

    def factory(name: str):
        s = _FakeExecSession(name)
        sess_holder.append(s)
        return s

    cfg = ExecConfig(
        project_root=proj,
        runs=["scripts/build.py"],
        gpus=["L4"],
        out_dir=tmp_path / "colab_out",
        poll_s=0.01,
        apply_outputs=True,
    )
    res = run_exec(cfg, session_factory=factory, log_fn=lambda _m: None)
    assert res["exit_code"] == 0
    assert res["changed_files"] == ["out/model.glb"]
    assert (proj / "out" / "model.glb").read_bytes() == b"built-asset"
    assert sess_holder[0].stopped == 1


def test_run_exec_returns_nonzero_and_still_stops_on_script_failure(tmp_path):
    proj = tmp_path / "proj"
    (proj / "scripts").mkdir(parents=True)
    (proj / "scripts" / "build.py").write_text("raise SystemExit(1)\n", encoding="utf-8")

    sess_holder: list[_FakeExecSession] = []

    def factory(name: str):
        s = _FakeExecSession(name, fail_status=True)
        sess_holder.append(s)
        return s

    cfg = ExecConfig(
        project_root=proj,
        runs=["scripts/build.py"],
        gpus=["L4"],
        out_dir=tmp_path / "colab_out",
        poll_s=0.01,
        apply_outputs=False,
    )
    res = run_exec(cfg, session_factory=factory, log_fn=lambda _m: None)
    assert res["exit_code"] == 1
    assert not (proj / "out" / "model.glb").exists()
    assert sess_holder[0].stopped == 1
