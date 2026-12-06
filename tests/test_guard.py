"""Unit tests for `colab_blender.guard`."""

from __future__ import annotations

from colab_blender.guard import (
    build_stop_command,
    guard_record_path,
    list_guards,
    safe_session_filename,
    start_guard,
    stop_guard,
)


def test_safe_session_filename():
    assert safe_session_filename("cb-render-1") == "cb-render-1"
    assert safe_session_filename("bad/name with spaces") == "bad_name_with_spaces"


def test_build_stop_command_order():
    cmd = build_stop_command("/bin/colab", "s1", config_path="/tmp/c.json", auth="adc")
    assert cmd == ["/bin/colab", "--config", "/tmp/c.json", "--auth", "adc", "stop", "-s", "s1"]


def test_start_list_and_stop_guard(tmp_path):
    rec = start_guard(
        "test-guard-session",
        max_hours=2.0,
        colab_exe="colab",
        config_path=tmp_path / "sessions-test.json",
        state_dir=tmp_path,
    )
    try:
        assert rec["pid"] > 0
        assert rec["session"] == "test-guard-session"
        assert guard_record_path("test-guard-session", state_dir=tmp_path).is_file()
        listed = list_guards(state_dir=tmp_path)
        assert len(listed) == 1
        assert listed[0]["pid"] == rec["pid"]
    finally:
        stopped = stop_guard("test-guard-session", state_dir=tmp_path)
    assert stopped is True
    assert not guard_record_path("test-guard-session", state_dir=tmp_path).exists()
    assert list_guards(state_dir=tmp_path) == []
