"""Unit tests for `colab_blender.config` and `colab-blender configure`."""

from __future__ import annotations

import builtins

import pytest

from colab_blender import cli
from colab_blender.config import (
    GPU_CATALOG,
    MAX_SAFE_PROBE_THREADS,
    UserDefaults,
    format_gpu_table,
    load_defaults,
    reset_defaults,
    save_defaults,
)


def test_save_load_and_reset_defaults(tmp_path):
    assert load_defaults(tmp_path) == UserDefaults()
    custom = UserDefaults(
        gpu="G4,L4",
        retry_seconds=45.0,
        probe_threads=2,
        primary_wait_minutes=5.0,
        max_hours=6.0,
        workers=2,
        auth="adc",
    )
    saved = save_defaults(custom, state_dir=tmp_path)
    assert saved.is_file()
    assert load_defaults(tmp_path) == custom
    assert reset_defaults(tmp_path) is True
    assert reset_defaults(tmp_path) is False
    assert load_defaults(tmp_path) == UserDefaults()


def test_defaults_validation_enforces_safe_probe_cap_and_min_retry(tmp_path):
    with pytest.raises(ValueError, match="probe_threads"):
        save_defaults(UserDefaults(probe_threads=MAX_SAFE_PROBE_THREADS + 1), state_dir=tmp_path)
    with pytest.raises(ValueError, match="retry_seconds"):
        save_defaults(UserDefaults(retry_seconds=5.0), state_dir=tmp_path)
    with pytest.raises(ValueError, match="Unsupported accelerator"):
        save_defaults(UserDefaults(gpu="FAKEGPU"), state_dir=tmp_path)


def test_gpu_table_lists_specs_and_costs():
    table = format_gpu_table()
    for code in GPU_CATALOG:
        assert code in table
    assert "CU/hr" in table
    assert "USD/hr" in table
    assert "colab usage" in table


def test_cli_configure_noninteractive_and_show(tmp_path, capsys):
    rc = cli.main(
        [
            "configure",
            "--state-dir",
            str(tmp_path),
            "--gpu",
            "G4,L4",
            "--retry-seconds",
            "45",
            "--probe-threads",
            "2",
            "--primary-wait-minutes",
            "5",
            "--max-hours",
            "6",
        ]
    )
    assert rc == 0
    loaded = load_defaults(tmp_path)
    assert loaded.gpu == "G4,L4"
    assert loaded.retry_seconds == 45.0
    assert loaded.probe_threads == 2
    assert loaded.primary_wait_minutes == 5.0
    assert loaded.max_hours == 6.0

    rc_show = cli.main(["configure", "--state-dir", str(tmp_path), "--show"])
    assert rc_show == 0
    out = capsys.readouterr().out
    assert "G4,L4" in out
    assert "NVIDIA RTX PRO 6000 Blackwell" in out


def test_cli_configure_interactive_only_prompts_for_missing_options(tmp_path, monkeypatch, capsys):
    prompts_seen: list[str] = []
    # Only probe_threads, primary_wait_minutes, and max_hours should be asked when
    # --gpu and --retry-seconds are already provided.
    answers = iter(["2", "2", "1"])

    def fake_input(prompt: str) -> str:
        prompts_seen.append(prompt)
        return next(answers)

    monkeypatch.setattr(builtins, "input", fake_input)
    rc = cli.main(
        [
            "configure",
            "--state-dir",
            str(tmp_path),
            "--gpu",
            "G4,L4",
            "--retry-seconds",
            "60",
            "--interactive",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Target GPU and fallback order:" not in out
    assert "Retry interval when GPU capacity is unavailable:" not in out
    assert "Concurrent acquisition probes per worker" in out
    assert "Wait window for primary GPU (G4)" in out
    assert "Safety watchdog limit" in out
    assert len(prompts_seen) == 3

    loaded = load_defaults(tmp_path)
    assert loaded.gpu == "G4,L4"
    assert loaded.retry_seconds == 60.0
    assert loaded.probe_threads == 2
    assert loaded.primary_wait_minutes == 5.0
    assert loaded.max_hours == 2.0
