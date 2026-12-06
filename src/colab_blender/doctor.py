"""Preflight check (`colab-blender doctor`) for CLI install, auth, and balance."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .colab_client import clean_output, find_colab_binary, last_meaningful_line, parse_sessions_output
from .guard import NO_WINDOW, list_guards
from .pack import find_local_blender


def _run_plain(cmd: list[str], timeout: int = 60) -> tuple[int, str]:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    kwargs: dict[str, object] = {
        "stdin": subprocess.DEVNULL,
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
        "env": env,
    }
    if os.name == "nt":
        kwargs["creationflags"] = NO_WINDOW
    try:
        proc = subprocess.run(cmd, **kwargs)  # type: ignore[arg-type]
        return proc.returncode, (proc.stdout or "") + "\n" + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "timed out"
    except OSError as exc:
        return 1, str(exc)


def run_doctor(*, auth: str | None = None, state_dir: Path | None = None) -> int:
    """Inspect local setup and print status lines. Never prints tokens or secrets."""
    ok = True
    print(f"[ok]   Python {sys.version.split()[0]}")

    try:
        colab_exe = find_colab_binary()
    except FileNotFoundError as exc:
        print(f"[fail] colab CLI: {exc}")
        return 1

    on_path = shutil.which("colab") is not None
    rc, ver_out = _run_plain([colab_exe, "version"], timeout=30)
    ver_line = last_meaningful_line(ver_out) if rc == 0 else f"unknown (rc={rc})"
    print(f"[ok]   colab CLI: {colab_exe} ({ver_line})")
    if not on_path:
        local_bin = str(Path.home() / ".local" / "bin")
        print(f"[warn] `colab` is not on PATH. Add {local_bin} to PATH for direct shell use.")

    base_cmd = [colab_exe]
    if auth:
        base_cmd.extend(["--auth", auth])

    rc, sess_out = _run_plain([*base_cmd, "sessions"], timeout=60)
    if rc != 0:
        ok = False
        low = sess_out.lower()
        if "to authorize colab-cli" in low or "enter the authorization code" in low:
            print("[fail] Colab auth: not signed in yet.")
        else:
            print(f"[fail] Colab auth: {last_meaningful_line(sess_out)}")
        print("       Option A (personal PC, no Google Cloud project needed):")
        print("         Run `colab sessions` in your own terminal, open the printed Google URL,")
        print("         approve access, and paste the authorization code back.")
        print("       Option B (headless Linux / SSH / locked keyring):")
        print(
            "         gcloud auth application-default login "
            "--scopes=openid,https://www.googleapis.com/auth/cloud-platform,"
            "https://www.googleapis.com/auth/userinfo.email,"
            "https://www.googleapis.com/auth/colaboratory"
        )
        print("         Then save `--auth adc` with `colab-blender configure --auth adc`.")
    else:
        sessions = parse_sessions_output(sess_out)
        if sessions:
            print(f"[warn] Active Colab sessions ({len(sessions)}) — billing compute units:")
            for s in sessions:
                print(f"       - [{s.name}] Hardware={s.hardware or '?'} Shape={s.shape or '?'}")
        else:
            print("[ok]   Colab auth: signed in, 0 active sessions.")

        rc_u, usage_out = _run_plain([*base_cmd, "usage"], timeout=60)
        if rc_u == 0:
            usage_lines = clean_output(usage_out)
            if usage_lines:
                print("[ok]   Colab usage: " + " | ".join(usage_lines[:3]))

    guards = list_guards(state_dir=state_dir)
    if guards:
        print(f"[info] Active local safety guards: {len(guards)} ({', '.join(g['session'] for g in guards)})")

    if importlib.util.find_spec("PIL") is not None:
        print("[ok]   Pillow: installed (pixel decode and blank-frame checks enabled).")
    else:
        print("[info] Pillow: not installed (optional; install `colab-blender[verify]` for blank-frame checks).")

    local_blender = find_local_blender()
    if local_blender:
        print(f"[ok]   Local Blender: {local_blender} (available for `colab-blender pack`).")
    else:
        print("[info] Local Blender: not found (not required for rendering already-packed .blend files).")

    return 0 if ok else 1
