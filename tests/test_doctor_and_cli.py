"""Unit tests for `colab_blender.doctor` and `colab_blender.cli`."""

from __future__ import annotations

from colab_blender import cli, doctor


def test_doctor_fails_cleanly_when_colab_missing(monkeypatch, capsys):
    def missing():
        raise FileNotFoundError("not installed")

    monkeypatch.setattr(doctor, "find_colab_binary", missing)
    rc = doctor.run_doctor()
    out = capsys.readouterr().out
    assert rc == 1
    assert "[fail] colab CLI:" in out


def test_doctor_reports_not_signed_in_cleanly_on_oauth_prompt(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "find_colab_binary", lambda: "/fake/colab")
    monkeypatch.setattr(doctor.shutil, "which", lambda _name: "/fake/colab")
    monkeypatch.setattr(doctor, "find_local_blender", lambda: None)

    def fake_run_plain(cmd, timeout=60):
        if "version" in cmd:
            return 0, "0.8.1\n"
        if "sessions" in cmd:
            return 1, "To authorize colab-cli, visit this URL...\nEnter the authorization code: EOFError"
        raise AssertionError(f"Unexpected cmd: {cmd}")

    monkeypatch.setattr(doctor, "_run_plain", fake_run_plain)
    rc = doctor.run_doctor()
    out = capsys.readouterr().out
    assert rc == 1
    assert "[fail] Colab auth: not signed in yet." in out
    assert "Option A (personal PC" in out
    assert "Option B (headless Linux" in out


def test_doctor_passes_when_signed_in(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(doctor, "find_colab_binary", lambda: "/fake/colab")
    monkeypatch.setattr(doctor.shutil, "which", lambda _name: "/fake/colab")
    monkeypatch.setattr(doctor, "find_local_blender", lambda: "/fake/blender")

    def fake_run_plain(cmd, timeout=60):
        if "version" in cmd:
            return 0, "0.8.1\n"
        if "sessions" in cmd:
            return 0, "No active sessions\n"
        if "usage" in cmd:
            return 0, "Compute units remaining: 100.0\n"
        raise AssertionError(f"Unexpected cmd: {cmd}")

    monkeypatch.setattr(doctor, "_run_plain", fake_run_plain)
    rc = doctor.run_doctor(state_dir=tmp_path)
    out = capsys.readouterr().out
    assert rc == 0
    assert "[ok]   Colab auth: signed in, 0 active sessions." in out
    assert "Compute units remaining" in out


def test_cli_parses_all_subcommands():
    parser = cli.build_parser()
    cfg = parser.parse_args(["configure", "--gpu", "G4,L4", "--retry-seconds", "45", "--probe-threads", "2"])
    assert cfg.command == "configure"
    assert cfg.retry_seconds == 45.0
    assert cfg.probe_threads == 2
    assert parser.parse_args(["doctor"]).command == "doctor"
    assert parser.parse_args(["pack", "a.blend", "b.blend"]).command == "pack"
    ren = parser.parse_args(
        ["render", "scene.blend", "--frames", "1..10", "--out", "./out", "--workers", "2", "--probe-threads", "2"]
    )
    assert ren.command == "render"
    assert ren.workers == 2
    assert ren.probe_threads == 2
    ex = parser.parse_args(["exec", "--run", "scripts/build.py", "--gpu", "L4,T4", "--retry-seconds", "60"])
    assert ex.command == "exec"
    assert ex.run == ["scripts/build.py"]
    assert ex.retry_seconds == 60.0
    st = parser.parse_args(["stop", "--all"])
    assert st.command == "stop"
    assert st.all is True
