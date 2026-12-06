"""Detached local safety watchdog that stops a Colab session after a time limit.

Colab VM lifetimes are unpredictable: an idle VM can keep billing compute units for
hours if the controlling script, terminal, or agent dies unexpectedly. Starting a
detached local watchdog guarantees that `colab stop -s <session>` runs after
`max_hours` even if the parent process is killed.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

NO_WINDOW = 0x08000000 if os.name == "nt" else 0
DETACHED = 0x00000008 if os.name == "nt" else 0

DEFAULT_STATE_DIR = Path.home() / ".config" / "colab-cli" / "colab-blender"


def safe_session_filename(session: str) -> str:
    """Convert a session name into a safe single-component filename."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", session.strip())
    return cleaned or "default"


def guard_dir(state_dir: Path | None = None) -> Path:
    """Return the directory where detached guard PID records live."""
    base = Path(state_dir) if state_dir is not None else DEFAULT_STATE_DIR
    return base / "guards"


def guard_record_path(session: str, state_dir: Path | None = None) -> Path:
    """Return the JSON metadata file path for a session's guard process."""
    return guard_dir(state_dir) / f"{safe_session_filename(session)}.json"


def build_stop_command(
    colab_exe: str,
    session: str,
    config_path: str | Path | None = None,
    auth: str | None = None,
) -> list[str]:
    """Build the `colab stop` argv list with global flags before the subcommand."""
    cmd = [colab_exe]
    if config_path:
        cmd.extend(["--config", str(config_path)])
    if auth:
        cmd.extend(["--auth", auth])
    cmd.extend(["stop", "-s", session])
    return cmd


def _guard_child_script(delay_seconds: int, stop_cmd: list[str], record_path: str) -> str:
    """Generate the small self-contained Python program run by the detached guard."""
    return (
        "import os, subprocess, time\n"
        f"time.sleep({int(delay_seconds)})\n"
        "env = dict(os.environ, PYTHONIOENCODING='utf-8')\n"
        f"kwargs = {{'capture_output': True, 'env': env}}\n"
        "if os.name == 'nt':\n"
        f"    kwargs['creationflags'] = {NO_WINDOW}\n"
        f"subprocess.run({stop_cmd!r}, **kwargs)\n"
        "try:\n"
        f"    os.remove({record_path!r})\n"
        "except OSError:\n"
        "    pass\n"
    )


def start_guard(
    session: str,
    max_hours: float,
    colab_exe: str,
    config_path: str | Path | None = None,
    auth: str | None = None,
    state_dir: Path | None = None,
) -> dict[str, Any]:
    """Spawn a detached guard process that stops `session` after `max_hours`.

    Stops any previous guard recorded for the same session name first so an older
    timer cannot terminate a newly reserved VM.
    """
    if max_hours <= 0:
        raise ValueError("max_hours must be greater than 0")

    stop_guard(session, state_dir=state_dir)

    delay_seconds = max(1, int(round(max_hours * 3600)))
    stop_cmd = build_stop_command(colab_exe, session, config_path=config_path, auth=auth)
    rec_path = guard_record_path(session, state_dir=state_dir)
    rec_path.parent.mkdir(parents=True, exist_ok=True)

    code = _guard_child_script(delay_seconds, stop_cmd, str(rec_path))
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = DETACHED | NO_WINDOW
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen([sys.executable, "-c", code], **popen_kwargs)
    now = time.time()
    record = {
        "pid": proc.pid,
        "session": session,
        "config_path": str(config_path) if config_path else None,
        "auth": auth,
        "started_at": now,
        "deadline_at": now + delay_seconds,
        "max_hours": max_hours,
    }
    rec_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def stop_guard(session: str, state_dir: Path | None = None) -> bool:
    """Terminate the detached guard process for `session` if one is recorded."""
    rec_path = guard_record_path(session, state_dir=state_dir)
    if not rec_path.exists():
        return False
    try:
        record = json.loads(rec_path.read_text(encoding="utf-8"))
        pid = int(record["pid"])
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        rec_path.unlink(missing_ok=True)
        return False

    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/F"],
                capture_output=True,
                creationflags=NO_WINDOW,
                check=False,
            )
        else:
            os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    finally:
        rec_path.unlink(missing_ok=True)
    return True


def list_guards(state_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return all guard metadata records currently stored on disk."""
    gdir = guard_dir(state_dir)
    if not gdir.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(gdir.glob("*.json")):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return records
