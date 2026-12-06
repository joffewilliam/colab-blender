"""Unit tests for `colab_blender.colab_client`."""

from __future__ import annotations

import hashlib
import os
import shlex
import subprocess
import time
from pathlib import Path

import pytest

from colab_blender.colab_client import (
    ColabAuthError,
    ColabError,
    ColabSession,
    clean_output,
    parse_gpu_list,
    parse_sessions_output,
    sha256_file,
)


def test_clean_output_strips_update_banner():
    raw = (
        "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)\n"
        "[colab] Run 'colab update' to update.\n"
        "[colab] To silence this check, set \"enable_update_check\": false\n"
        "[w1] m-s-abc | Hardware: L4 | Shape: STANDARD | Variant: GPU\n"
    )
    assert clean_output(raw) == ["[w1] m-s-abc | Hardware: L4 | Shape: STANDARD | Variant: GPU"]


def test_parse_sessions_output():
    raw = (
        "[colab] No active sessions found on server.\n"
        "[cb-1] m-s-aaa | Hardware: G4 | Shape: STANDARD | Variant: GPU | Status: IDLE\n"
        "[cb-2] m-s-bbb | Hardware: CPU | Shape: HIGHMEM | Variant: DEFAULT\n"
    )
    parsed = parse_sessions_output(raw)
    assert len(parsed) == 2
    assert parsed[0].name == "cb-1"
    assert parsed[0].hardware == "G4"
    assert parsed[0].variant == "GPU"
    assert parsed[1].name == "cb-2"
    assert parsed[1].shape == "HIGHMEM"


def test_parse_sessions_output_empty_server_message():
    raw = (
        "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)\n"
        "[colab] No active sessions found on server.\n"
    )
    assert parse_sessions_output(raw) == []


def test_parse_gpu_list():
    assert parse_gpu_list("g4, L4 , t4") == ["G4", "L4", "T4"]
    assert parse_gpu_list("cpu") == ["CPU"]
    with pytest.raises(ValueError):
        parse_gpu_list("RTX4090")
    with pytest.raises(ValueError):
        parse_gpu_list(" , ")


def test_run_colab_places_global_flags_before_subcommand_and_sets_utf8(tmp_path, monkeypatch):
    seen: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["env"] = kwargs["env"]
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    sess = ColabSession("worker-1", colab_exe="/fake/colab", auth="adc", state_dir=tmp_path)
    rc, out = sess.run_colab("sessions")
    assert rc == 0
    assert "ok" in out
    cmd = seen["cmd"]
    assert cmd[:5] == ["/fake/colab", "--config", str(tmp_path / "sessions-worker-1.json"), "--auth", "adc"]
    assert cmd[5] == "sessions"
    env = seen["env"]
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert env["COLAB_CLI_ASSIGN_RETRIES"] == "0"


def test_run_colab_closes_stdin_by_default_and_detects_oauth_prompt(tmp_path, monkeypatch):
    seen_kwargs: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        seen_kwargs.update(kwargs)
        return subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="To authorize colab-cli, visit this URL\nEnter the authorization code: "
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    sess = ColabSession("w1", colab_exe="/fake/colab", state_dir=tmp_path)
    with pytest.raises(ColabAuthError):
        sess.acquire(["L4"], deadline=time.time() + 10)
    assert seen_kwargs.get("stdin") is subprocess.DEVNULL


def test_acquire_falls_back_to_second_gpu_and_cleans_failed_attempt(tmp_path, monkeypatch):
    calls: list[tuple[str, ...]] = []

    def fake_run_colab(self, *args, **kwargs):
        calls.append(args)
        if args[0] == "sessions":
            return 0, "No active sessions"
        if args[:4] == ("new", "-s", "w1", "--gpu") and args[4] == "G4":
            return 1, "503 Service Unavailable"
        if args[:3] == ("stop", "-s", "w1"):
            return 0, "stopped"
        if args[:4] == ("new", "-s", "w1", "--gpu") and args[4] == "L4":
            return 0, "Session READY"
        raise AssertionError(f"Unexpected call: {args}")

    monkeypatch.setattr(ColabSession, "run_colab", fake_run_colab)
    sess = ColabSession("w1", colab_exe="/fake/colab", state_dir=tmp_path)
    ok = sess.acquire(["G4", "L4"], deadline=time.time() + 60, retry_sleep_s=0.01)
    assert ok is True
    assert sess.gpu == "L4"
    assert sess.alive is True
    assert ("stop", "-s", "w1") in calls


def test_acquire_raises_immediately_on_auth_error(tmp_path, monkeypatch):
    def fake_run_colab(self, *args, **kwargs):
        return 1, "HTTP Error 401 Unauthorized: No valid default credentials found"

    monkeypatch.setattr(ColabSession, "run_colab", fake_run_colab)
    sess = ColabSession("w1", colab_exe="/fake/colab", state_dir=tmp_path)
    with pytest.raises(ColabAuthError):
        sess.acquire(["L4"], deadline=time.time() + 60, retry_sleep_s=0.01)


def test_acquire_reuses_existing_active_session(tmp_path, monkeypatch):
    def fake_run_colab(self, *args, **kwargs):
        if args[0] == "sessions":
            return 0, "[w1] m-s-123 | Hardware: L4 | Shape: STANDARD | Variant: GPU"
        raise AssertionError(f"Should not allocate new session: {args}")

    monkeypatch.setattr(ColabSession, "run_colab", fake_run_colab)
    sess = ColabSession("w1", colab_exe="/fake/colab", state_dir=tmp_path)
    ok = sess.acquire(["G4", "L4"], deadline=time.time() + 60)
    assert ok is True
    assert sess.reused is True
    assert sess.gpu == "L4"


def test_chunked_upload_reassembles_and_verifies_sha256(tmp_path, monkeypatch):
    remote_fs: dict[str, bytes] = {}
    uploaded_paths: list[str] = []

    def fake_run_colab(self, *args, **kwargs):
        if args[0] == "upload":
            local_p, remote_p = args[3], args[4]
            remote_fs[remote_p] = Path(local_p).read_bytes()
            uploaded_paths.append(remote_p)
            return 0, "uploaded"
        raise AssertionError(f"Unexpected colab call: {args}")

    def fake_shell(self, cmd, **kwargs):
        if "sha256sum" in cmd:
            target = shlex.split(cmd)[3]
            if target in remote_fs:
                return 0, hashlib.sha256(remote_fs[target]).hexdigest()
            return 0, "MISSING"
        if cmd.startswith("mkdir -p"):
            return 0, ""
        if cmd.startswith("cat "):
            before_gt, after_gt = cmd.split(" > ", 1)
            parts = shlex.split(before_gt)[1:]
            dest = shlex.split(after_gt.split(" && ")[0])[0]
            remote_fs[dest] = b"".join(remote_fs.pop(p) for p in parts)
            return 0, ""
        raise AssertionError(f"Unexpected shell command: {cmd}")

    monkeypatch.setattr(ColabSession, "run_colab", fake_run_colab)
    monkeypatch.setattr(ColabSession, "shell", fake_shell)

    src = tmp_path / "scene.blend"
    payload = os.urandom(1000)
    src.write_bytes(payload)

    sess = ColabSession("w1", colab_exe="/fake/colab", state_dir=tmp_path)
    sess.upload_file(src, "/content/scene.blend", chunk_bytes=300)
    assert len(uploaded_paths) == 4
    assert remote_fs["/content/scene.blend"] == payload

    # Second upload with identical SHA-256 skips transfer completely.
    uploaded_paths.clear()
    sess.upload_file(src, "/content/scene.blend", chunk_bytes=300, skip_if_same=True)
    assert uploaded_paths == []


def test_chunked_download_reassembles_and_detects_corruption(tmp_path, monkeypatch):
    payload = os.urandom(1000)
    remote_fs: dict[str, bytes] = {"/content/out.tar": payload}
    corrupt_chunk = {"enabled": False}

    def fake_run_colab(self, *args, **kwargs):
        if args[0] == "download":
            remote_p, local_p = args[3], args[4]
            data = remote_fs[remote_p]
            if corrupt_chunk["enabled"]:
                data = b"X" * len(data)
            Path(local_p).write_bytes(data)
            return 0, "downloaded"
        raise AssertionError(f"Unexpected colab call: {args}")

    def fake_shell(self, cmd, **kwargs):
        if "stat -c %s" in cmd:
            target = "/content/out.tar"
            data = remote_fs[target]
            return 0, f"{len(data)}\n{hashlib.sha256(data).hexdigest()}"
        if "split -b" in cmd:
            prefix = "/content/out.tar.cb_dl_"
            chunk_size = 300
            parts = []
            for idx in range(0, len(payload), chunk_size):
                name = f"{prefix}{idx // chunk_size:03d}"
                remote_fs[name] = payload[idx : idx + chunk_size]
                parts.append(name)
            return 0, "\n".join(parts)
        if cmd.startswith("rm -f"):
            for k in list(remote_fs):
                if ".cb_dl_" in k:
                    del remote_fs[k]
            return 0, ""
        raise AssertionError(f"Unexpected shell command: {cmd}")

    monkeypatch.setattr(ColabSession, "run_colab", fake_run_colab)
    monkeypatch.setattr(ColabSession, "shell", fake_shell)

    sess = ColabSession("w1", colab_exe="/fake/colab", state_dir=tmp_path)
    dst = tmp_path / "downloaded.tar"
    sess.download_file("/content/out.tar", dst, chunk_bytes=300)
    assert dst.read_bytes() == payload
    assert sha256_file(dst) == hashlib.sha256(payload).hexdigest()
    assert not any(".cb_dl_" in k for k in remote_fs)

    # Corrupted chunk fails SHA-256 verification and leaves no partial target file.
    corrupt_chunk["enabled"] = True
    bad_dst = tmp_path / "bad.tar"
    with pytest.raises(ColabError, match="SHA-256 mismatch"):
        sess.download_file("/content/out.tar", bad_dst, chunk_bytes=300)
    assert not bad_dst.exists()


def test_acquire_rejects_probe_threads_above_safe_cap(tmp_path):
    sess = ColabSession("w1", colab_exe="/fake/colab", state_dir=tmp_path)
    with pytest.raises(ValueError, match="probe_threads"):
        sess.acquire(["G4"], deadline=time.time() + 10, probe_threads=4)


def test_acquire_multiprobes_immediately_stops_duplicate_winner(tmp_path, monkeypatch):
    import threading
    from colab_blender import colab_client

    barrier = threading.Barrier(2)
    stopped_sessions: list[str] = []
    lock = threading.Lock()

    def fake_run_colab(self, *args, **kwargs):
        if args[0] == "sessions":
            return 0, "[colab] No active sessions found on server."
        if args[0] == "new":
            # Both probes succeed simultaneously; only one may be kept.
            barrier.wait(timeout=5)
            return 0, "READY"
        if args[0] == "stop":
            with lock:
                stopped_sessions.append(args[2])
            return 0, "stopped"
        raise AssertionError(f"Unexpected call: {args}")

    monkeypatch.setattr(ColabSession, "run_colab", fake_run_colab)
    monkeypatch.setattr(colab_client, "PROBE_STAGGER_SECONDS", 0.0)

    sess = ColabSession("race", colab_exe="/fake/colab", state_dir=tmp_path)
    ok = sess.acquire(["G4"], deadline=time.time() + 30, probe_threads=2, retry_sleep_s=0.01)
    assert ok is True
    assert sess.alive is True
    assert sess.gpu == "G4"
    assert sess.name in ("race-p1", "race-p2")
    # The duplicate winning probe MUST have been stopped immediately.
    expected_loser = "race-p2" if sess.name == "race-p1" else "race-p1"
    assert stopped_sessions == [expected_loser]


def test_acquire_multiprobes_steps_down_on_rate_limit(tmp_path, monkeypatch):
    from colab_blender import colab_client

    seen_names: list[str] = []

    def fake_run_colab(self, *args, **kwargs):
        if args[0] == "sessions":
            return 0, "[colab] No active sessions found on server."
        if args[0] == "new":
            seen_names.append(args[2])
            if args[2].startswith("rl-p"):
                return 1, "429 Too Many Requests"
            return 0, "READY"
        if args[0] == "stop":
            return 0, "stopped"
        raise AssertionError(f"Unexpected call: {args}")

    monkeypatch.setattr(ColabSession, "run_colab", fake_run_colab)
    monkeypatch.setattr(colab_client, "PROBE_STAGGER_SECONDS", 0.0)

    sess = ColabSession("rl", colab_exe="/fake/colab", state_dir=tmp_path)
    ok = sess.acquire(["G4"], deadline=time.time() + 30, probe_threads=2, retry_sleep_s=0.01)
    assert ok is True
    # After 429 on probe round, second round stepped down to single-thread session `rl`.
    assert sess.name == "rl"
    assert "rl" in seen_names


def test_acquire_primary_wait_holds_before_fallback(tmp_path, monkeypatch):
    requested_gpus: list[str] = []
    clock = {"now": 1000.0}

    monkeypatch.setattr(time, "time", lambda: clock["now"])
    monkeypatch.setattr(time, "sleep", lambda s: clock.__setitem__("now", clock["now"] + s))

    def fake_run_colab(self, *args, **kwargs):
        if args[0] == "sessions":
            return 0, "[colab] No active sessions found on server."
        if args[0] == "new":
            gpu = args[4]
            requested_gpus.append(gpu)
            if gpu == "L4":
                return 0, "READY"
            return 1, "503 Service Unavailable"
        if args[0] == "stop":
            return 0, "stopped"
        raise AssertionError(f"Unexpected call: {args}")

    monkeypatch.setattr(ColabSession, "run_colab", fake_run_colab)
    sess = ColabSession("w1", colab_exe="/fake/colab", state_dir=tmp_path)
    ok = sess.acquire(
        ["G4", "L4"],
        deadline=clock["now"] + 600,
        retry_sleep_s=30.0,
        primary_wait_minutes=1.0,
    )
    assert ok is True
    assert sess.gpu == "L4"
    # First two attempts (t=1000, t=1030) only requested G4; at t=1060 it widened to G4 then L4.
    assert requested_gpus == ["G4", "G4", "G4", "L4"]
