"""Unit tests for `colab_blender.remote_scripts`."""

from __future__ import annotations

import pytest

from colab_blender.remote_scripts import (
    REMOTE_RENDER_WORKER_PY,
    REMOTE_SCRIPT_RUNNER_SH,
    blender_major_minor,
    blender_mirror_urls,
)


def test_blender_mirror_urls_rotation_and_custom():
    urls0 = blender_mirror_urls("5.2.0", worker_index=0)
    urls1 = blender_mirror_urls("5.2.0", worker_index=1)
    assert len(urls0) == 4
    assert urls0[0].endswith("/Blender5.2/blender-5.2.0-linux-x64.tar.xz")
    assert urls1[0] == urls0[1]

    custom = blender_mirror_urls("4.5.2", custom_url="https://example.com/custom.tar.xz")
    assert custom[0] == "https://example.com/custom.tar.xz"
    assert custom[1].endswith("/Blender4.5/blender-4.5.2-linux-x64.tar.xz")


def test_blender_version_validation():
    assert blender_major_minor("5.2.0") == "5.2"
    with pytest.raises(ValueError):
        blender_mirror_urls("5.2")


def test_remote_render_worker_compiles_and_uses_gpu_oidn():
    compile(REMOTE_RENDER_WORKER_PY, "cb_remote_worker.py", "exec")
    assert "denoising_use_gpu" in REMOTE_RENDER_WORKER_PY
    assert "OPTIX" in REMOTE_RENDER_WORKER_PY
    assert "CUDA" in REMOTE_RENDER_WORKER_PY
    assert "CB_SETUP_OK" in REMOTE_RENDER_WORKER_PY
    assert "start_new_session=True" in REMOTE_RENDER_WORKER_PY


def test_remote_script_runner_captures_changed_files_and_writes_final_last():
    assert "find . -type f -newer" in REMOTE_SCRIPT_RUNNER_SH
    assert "timeout " in REMOTE_SCRIPT_RUNNER_SH
    assert REMOTE_SCRIPT_RUNNER_SH.strip().endswith('cat "$OUT/status" > "$OUT/final"')
