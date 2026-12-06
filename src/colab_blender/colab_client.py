"""Wrapper around `google-colab-cli` for reliable headless Blender pipelines.

Handles the sharp edges discovered running Blender on Google Colab:
- Isolated per-session `--config` files so parallel workers never race on `sessions.json`.
- `PYTHONIOENCODING=utf-8` so Rich/Unicode output does not crash on Windows codepages.
- `COLAB_CLI_ASSIGN_RETRIES=0` so acquisition retry/fallback loops stay responsive.
- Chunked uploads (<=14 MB) and downloads (<=20 MB) with SHA-256 verification to stay
  under Colab's Jupyter `/api/contents` base64 proxy body limits.
- Cleanup of zombie sessions left behind by failed `colab new` calls.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import MAX_SAFE_PROBE_THREADS, MIN_RETRY_SECONDS
from .guard import DEFAULT_STATE_DIR, NO_WINDOW, safe_session_filename, start_guard, stop_guard

UPLOAD_CHUNK_BYTES = 14 * 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 20 * 1024 * 1024
PROBE_STAGGER_SECONDS = 1.5
VALID_GPUS = ("T4", "L4", "G4", "A100", "H100")

_UPDATE_BANNER_FRAGMENTS = (
    "A new version of Colab CLI",
    "Run 'colab update'",
    "enable_update_check",
)

_SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)"
    r"\s*\|\s*Hardware:\s*(?P<hardware>[^|\n]+)"
    r"(?:\s*\|\s*Shape:\s*(?P<shape>[^|\n]+))?"
    r"(?:\s*\|\s*Variant:\s*(?P<variant>[^|\n]+))?"
)

_AUTH_ERROR_FRAGMENTS = (
    "no valid default credentials",
    "invalid_grant",
    "invalid_client",
    "401 unauthorized",
    "http error 401",
    "reauthentication is needed",
    "client oauth config not found",
    "to authorize colab-cli",
    "enter the authorization code",
)

_QUOTA_ERROR_FRAGMENTS = (
    "toomanyassignmentserror",
    "too many assignments",
    "allocation refused",
    "precondition failed",
    "insufficient compute units",
    "exceeded",
)

_RETRYABLE_ALLOC_FRAGMENTS = (
    "service unavailable",
    "503",
    "429",
    "too many requests",
    "rate limit",
    "temporarily unavailable",
    "timed out",
    "connection reset",
    "try again",
)

_RATE_LIMIT_FRAGMENTS = (
    "429",
    "too many requests",
    "rate limit",
)


@dataclass(frozen=True)
class SessionInfo:
    """Parsed line from `colab sessions` output."""

    name: str
    endpoint: str
    hardware: str
    shape: str
    variant: str
    raw: str


class ColabError(RuntimeError):
    """Base error raised by Colab CLI operations."""


class ColabAuthError(ColabError):
    """Raised when `colab` is not authenticated or credentials are rejected."""


def find_colab_binary(override: str | None = None) -> str:
    """Locate the `colab` CLI executable across PATH and uv's default bin directory."""
    candidates: list[str] = []
    if override:
        candidates.append(override)
    env_bin = os.environ.get("COLAB_CLI_BIN", "").strip()
    if env_bin:
        candidates.append(env_bin)
    found = shutil.which("colab")
    if found:
        candidates.append(found)
    local_bin = Path.home() / ".local" / "bin"
    if os.name == "nt":
        candidates.append(str(local_bin / "colab.exe"))
    else:
        candidates.append(str(local_bin / "colab"))

    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand

    raise FileNotFoundError(
        "The `colab` CLI (google-colab-cli) was not found. "
        "Install it with `uv tool install google-colab-cli` (or `pip install google-colab-cli`) "
        "and ensure `~/.local/bin` is on PATH. See docs/setup.md."
    )


def clean_output(text: str) -> list[str]:
    """Return non-empty output lines with Colab CLI update banners removed."""
    lines: list[str] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if any(frag in stripped for frag in _UPDATE_BANNER_FRAGMENTS):
            continue
        lines.append(stripped)
    return lines


def last_meaningful_line(text: str, max_len: int = 200) -> str:
    """Return the last non-banner line from CLI output."""
    lines = clean_output(text)
    return lines[-1][:max_len] if lines else ""


def parse_sessions_output(text: str) -> list[SessionInfo]:
    """Parse active sessions printed by `colab sessions`."""
    sessions: list[SessionInfo] = []
    for line in clean_output(text):
        if line.startswith("[colab] "):
            continue
        match = _SESSION_LINE_RE.match(line)
        if not match:
            continue
        sessions.append(
            SessionInfo(
                name=match.group("name").strip(),
                endpoint=match.group("endpoint").strip(),
                hardware=(match.group("hardware") or "").strip(),
                shape=(match.group("shape") or "").strip(),
                variant=(match.group("variant") or "").strip(),
                raw=line,
            )
        )
    return sessions


def sha256_file(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a local file in 1 MB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def parse_gpu_list(spec: str) -> list[str]:
    """Parse a comma-separated GPU preference list like `G4,L4,T4` or `CPU`."""
    items = [item.strip().upper() for item in spec.split(",") if item.strip()]
    if not items:
        raise ValueError("GPU list cannot be empty")
    for item in items:
        if item != "CPU" and item not in VALID_GPUS:
            allowed = ", ".join((*VALID_GPUS, "CPU"))
            raise ValueError(f"Unsupported accelerator {item!r}. Expected one of: {allowed}")
    return items


class ColabSession:
    """One named Colab runtime driven through an isolated `colab --config` file."""

    def __init__(
        self,
        name: str,
        *,
        colab_exe: str | None = None,
        auth: str | None = None,
        state_dir: Path | None = None,
        config_path: Path | None = None,
    ) -> None:
        self.name = name
        self.colab_exe = colab_exe or find_colab_binary()
        self.auth = auth or os.environ.get("COLAB_BLENDER_AUTH", "").strip() or None
        self.state_dir = Path(state_dir) if state_dir is not None else DEFAULT_STATE_DIR
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if config_path is not None:
            self.config_path = Path(config_path)
        else:
            self.config_path = self.state_dir / f"sessions-{safe_session_filename(name)}.json"
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.gpu: str | None = None
        self.alive = False
        self.reused = False

    def _base_cmd(self) -> list[str]:
        cmd = [self.colab_exe, "--config", str(self.config_path)]
        if self.auth:
            cmd.extend(["--auth", self.auth])
        return cmd

    def _subprocess_env(self, extra_env: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
        if extra_env:
            env.update(extra_env)
        return env

    def run_colab(
        self,
        *args: str,
        stdin_text: str | None = None,
        timeout: int = 600,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[int, str]:
        """Run `colab` with isolated state and UTF-8 encoding."""
        cmd = [*self._base_cmd(), *args]
        kwargs: dict[str, object] = {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "timeout": timeout,
            "env": self._subprocess_env(extra_env),
        }
        if stdin_text is not None:
            kwargs["input"] = stdin_text
        else:
            # Close stdin so an unauthenticated `colab` OAuth prompt fails fast
            # with EOFError instead of hanging until timeout.
            kwargs["stdin"] = subprocess.DEVNULL
        if os.name == "nt":
            kwargs["creationflags"] = NO_WINDOW
        try:
            proc = subprocess.run(cmd, **kwargs)  # type: ignore[arg-type]
            return proc.returncode, (proc.stdout or "") + "\n" + (proc.stderr or "")
        except subprocess.TimeoutExpired:
            return 124, f"colab {args[0] if args else ''} timed out after {timeout}s"

    def list_sessions(self, timeout: int = 120) -> tuple[int, list[SessionInfo], str]:
        """Return `(returncode, parsed_sessions, raw_output)` from `colab sessions`."""
        rc, out = self.run_colab("sessions", timeout=timeout)
        return rc, parse_sessions_output(out), out

    def exists(self) -> bool:
        """Return True unless `colab sessions` succeeds and omits this session."""
        rc, sessions, _ = self.list_sessions(timeout=120)
        if rc != 0:
            return True
        return any(s.name == self.name for s in sessions)

    def _probe_target_once(
        self,
        target: str,
        *,
        attempt: int,
        high_mem: bool,
        probe_threads: int,
        stop_event: threading.Event | None,
        log: Callable[[str], None],
    ) -> tuple[bool, bool, bool, str]:
        """Try to allocate `target` using 1..MAX_SAFE_PROBE_THREADS isolated probes.

        Returns `(acquired, retryable, rate_limited, reason)`.
        When multiple probes run, any extra probe that also succeeds is stopped
        immediately so duplicate billable VMs are never left running.
        """
        if probe_threads <= 1:
            cmd = ["new", "-s", self.name]
            if target != "CPU":
                cmd.extend(["--gpu", target])
            if high_mem:
                cmd.append("--high-mem")
            t0 = time.time()
            rc, out = self.run_colab(*cmd, timeout=900)
            if rc == 0:
                self.gpu = target
                self.alive = True
                self.reused = False
                log(f"[{self.name}] Reserved {target} session (attempt {attempt}, {time.time() - t0:.0f}s)")
                return True, True, False, ""
            reason = last_meaningful_line(out)
            if _looks_like_auth_error(out):
                raise ColabAuthError(f"Colab authentication failed: {reason}")
            log(f"[{self.name}] {target} unavailable (attempt {attempt}): {reason}")
            # A failed `colab new` can still leave a partial assignment behind; clean it up.
            self.run_colab("stop", "-s", self.name, timeout=180)
            low = out.lower()
            retryable = any(tok in low for tok in _RETRYABLE_ALLOC_FRAGMENTS)
            rate_limited = any(tok in low for tok in _RATE_LIMIT_FRAGMENTS)
            return False, retryable, rate_limited, reason

        winner_lock = threading.Lock()
        winner_event = threading.Event()
        winner: dict[str, ColabSession | None] = {"session": None}
        auth_err: list[ColabAuthError] = []
        results: list[tuple[bool, bool, str]] = []
        t0 = time.time()

        def run_probe(probe_idx: int) -> None:
            if probe_idx > 0 and PROBE_STAGGER_SECONDS > 0:
                # Stagger probes slightly so a fast win prevents extra API calls.
                if winner_event.wait(PROBE_STAGGER_SECONDS * probe_idx):
                    return
            if winner_event.is_set() or (stop_event and stop_event.is_set()):
                return

            probe_name = f"{self.name}-p{probe_idx + 1}"
            probe_sess = ColabSession(
                probe_name,
                colab_exe=self.colab_exe,
                auth=self.auth,
                state_dir=self.state_dir,
            )
            cmd = ["new", "-s", probe_name]
            if target != "CPU":
                cmd.extend(["--gpu", target])
            if high_mem:
                cmd.append("--high-mem")
            rc, out = probe_sess.run_colab(*cmd, timeout=900)
            if rc == 0:
                claimed = False
                with winner_lock:
                    if winner["session"] is None and not (stop_event and stop_event.is_set()):
                        winner["session"] = probe_sess
                        winner_event.set()
                        claimed = True
                if not claimed:
                    # Another probe already won: immediately stop the duplicate VM.
                    log(f"[{self.name}] Extra probe {probe_name} also succeeded; stopping duplicate VM immediately.")
                    probe_sess.run_colab("stop", "-s", probe_name, timeout=180)
                return

            reason = last_meaningful_line(out)
            if _looks_like_auth_error(out):
                with winner_lock:
                    auth_err.append(ColabAuthError(f"Colab authentication failed: {reason}"))
                    winner_event.set()
                return

            probe_sess.run_colab("stop", "-s", probe_name, timeout=180)
            low = out.lower()
            retryable = any(tok in low for tok in _RETRYABLE_ALLOC_FRAGMENTS)
            rate_limited = any(tok in low for tok in _RATE_LIMIT_FRAGMENTS)
            with winner_lock:
                results.append((retryable, rate_limited, reason))
                if rate_limited:
                    winner_event.set()

        threads: list[threading.Thread] = []
        for idx in range(probe_threads):
            th = threading.Thread(target=run_probe, args=(idx,), daemon=False)
            th.start()
            threads.append(th)
        for th in threads:
            th.join()

        if auth_err:
            raise auth_err[0]

        won = winner["session"]
        if won is not None:
            # Adopt the winning probe's isolated name and config path.
            self.name = won.name
            self.config_path = won.config_path
            self.gpu = target
            self.alive = True
            self.reused = False
            log(
                f"[{self.name}] Reserved {target} session via {probe_threads}-probe race "
                f"(attempt {attempt}, {time.time() - t0:.0f}s)"
            )
            return True, True, False, ""

        any_retryable = any(r[0] for r in results) if results else True
        any_rate_limited = any(r[1] for r in results)
        reason = results[-1][2] if results else "unavailable"
        log(f"[{self.name}] {target} unavailable across {probe_threads} probes (attempt {attempt}): {reason}")
        return False, any_retryable, any_rate_limited, reason

    def acquire(
        self,
        gpus: list[str],
        *,
        deadline: float,
        stop_event: threading.Event | None = None,
        high_mem: bool = False,
        reuse: bool = True,
        retry_sleep_s: float = 30.0,
        primary_wait_minutes: float = 0.0,
        probe_threads: int = 1,
        max_hours: float | None = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> bool:
        """Reserve a Colab VM (or reuse an existing active session of the same name).

        Starts a detached local guard when `max_hours` is provided so the VM is
        released even if this process terminates abnormally.
        """
        if not (1 <= int(probe_threads) <= MAX_SAFE_PROBE_THREADS):
            raise ValueError(
                f"probe_threads must be between 1 and {MAX_SAFE_PROBE_THREADS} (got {probe_threads})"
            )
        if retry_sleep_s < 0:
            raise ValueError("retry_sleep_s must be >= 0")

        log = log_fn or (lambda _msg: None)
        if reuse:
            rc, active, raw = self.list_sessions(timeout=120)
            if rc != 0 and _looks_like_auth_error(raw):
                raise ColabAuthError(f"Colab authentication failed: {last_meaningful_line(raw)}")
            for info in active:
                if info.name == self.name:
                    self.gpu = info.hardware or "UNKNOWN"
                    self.alive = True
                    self.reused = True
                    log(f"[{self.name}] Reusing active session ({self.gpu})")
                    if max_hours:
                        start_guard(
                            self.name,
                            max_hours,
                            self.colab_exe,
                            config_path=self.config_path,
                            auth=self.auth,
                            state_dir=self.state_dir,
                        )
                    return True

        primary_deadline = time.time() + max(0.0, primary_wait_minutes) * 60.0
        active_probes = int(probe_threads)
        attempt = 0
        while time.time() < deadline and not (stop_event and stop_event.is_set()):
            attempt += 1
            if primary_wait_minutes > 0 and len(gpus) > 1 and time.time() < primary_deadline:
                round_targets = [gpus[0]]
            else:
                round_targets = list(gpus)

            non_retryable_errors: list[str] = []
            saw_rate_limit = False
            for target in round_targets:
                if time.time() >= deadline or (stop_event and stop_event.is_set()):
                    break
                acquired, retryable, rate_limited, reason = self._probe_target_once(
                    target,
                    attempt=attempt,
                    high_mem=high_mem,
                    probe_threads=active_probes,
                    stop_event=stop_event,
                    log=log,
                )
                if acquired:
                    if max_hours:
                        start_guard(
                            self.name,
                            max_hours,
                            self.colab_exe,
                            config_path=self.config_path,
                            auth=self.auth,
                            state_dir=self.state_dir,
                        )
                    return True
                if rate_limited:
                    saw_rate_limit = True
                    if active_probes > 1:
                        active_probes = 1
                        log(f"[{self.name}] Rate limit hit; stepping down to 1 probe thread.")
                if not retryable:
                    non_retryable_errors.append(f"{target}: {reason}")

            if non_retryable_errors and len(non_retryable_errors) == len(round_targets):
                joined = "; ".join(non_retryable_errors)
                if any(tok in joined.lower() for tok in _QUOTA_ERROR_FRAGMENTS):
                    log(f"[{self.name}] Reached account concurrency or quota limit: {joined}")
                    return False

            remaining = deadline - time.time()
            if remaining <= 0 or (stop_event and stop_event.is_set()):
                break
            sleep_s = max(retry_sleep_s, MIN_RETRY_SECONDS) * (2.0 if saw_rate_limit else 1.0) if retry_sleep_s >= MIN_RETRY_SECONDS else retry_sleep_s
            sleep_for = min(sleep_s, max(0.0, remaining))
            if stop_event:
                stop_event.wait(sleep_for)
            else:
                time.sleep(sleep_for)

        return False

    def stop(self, *, cancel_guard: bool = True, log_fn: Callable[[str], None] | None = None) -> int:
        """Stop this Colab session and cancel its local safety guard."""
        log = log_fn or (lambda _msg: None)
        rc, out = self.run_colab("stop", "-s", self.name, timeout=300)
        self.alive = False
        if rc == 0:
            log(f"[{self.name}] Stopped session.")
            if cancel_guard:
                stop_guard(self.name, state_dir=self.state_dir)
        else:
            log(f"[{self.name}] Stop returned rc={rc}: {last_meaningful_line(out)}")
        return rc

    def exec_python(
        self,
        code: str,
        *,
        env: dict[str, str] | None = None,
        timeout: int = 600,
    ) -> tuple[int, str]:
        """Execute a Python snippet on the remote kernel via a temporary file."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", prefix="cb_exec_", encoding="utf-8", delete=False
        ) as fh:
            fh.write(code)
            script_path = fh.name
        try:
            args = ["exec", "-s", self.name, "-f", script_path, "--timeout", str(timeout)]
            for key, value in (env or {}).items():
                args.extend(["--env", f"{key}={value}"])
            return self.run_colab(*args, timeout=timeout + 120)
        finally:
            try:
                os.remove(script_path)
            except OSError:
                pass

    def shell(
        self,
        command: str,
        *,
        env: dict[str, str] | None = None,
        timeout: int = 600,
    ) -> tuple[int, str]:
        """Run a bash command on the VM via `colab exec` and return `(exit_code, output)`."""
        marker = "__CB_SHELL_EXIT__"
        code = (
            "import subprocess\n"
            f"r = subprocess.run(['bash', '-c', {command!r}], capture_output=True, text=True)\n"
            "if r.stdout:\n"
            "    print(r.stdout, end='')\n"
            "if r.stderr:\n"
            "    print(r.stderr, end='')\n"
            f"print('\\n{marker} ' + str(r.returncode), flush=True)\n"
        )
        rc, raw = self.exec_python(code, env=env, timeout=timeout)
        cleaned_lines = [ln for ln in raw.splitlines() if not ln.startswith("[colab]")]
        body = "\n".join(cleaned_lines)
        for line in reversed(cleaned_lines):
            if line.startswith(marker + " "):
                code_str = line[len(marker) + 1 :].strip()
                if code_str.lstrip("-").isdigit():
                    pos = body.rfind(marker + " ")
                    return int(code_str), body[:pos].rstrip("\n")
        return (rc if rc != 0 else 1), body

    def remote_sha256(self, remote_path: str) -> str | None:
        """Return the SHA-256 hex digest of a remote file, or None if missing."""
        q = shlex.quote(remote_path)
        rc, out = self.shell(f"if [ -f {q} ]; then sha256sum {q} | awk '{{print $1}}'; else echo MISSING; fi", timeout=120)
        if rc != 0:
            return None
        for line in reversed(clean_output(out)):
            if line == "MISSING":
                return None
            if re.fullmatch(r"[0-9a-fA-F]{64}", line):
                return line.lower()
        return None

    def upload_file(
        self,
        local_path: str | Path,
        remote_path: str,
        *,
        chunk_bytes: int = UPLOAD_CHUNK_BYTES,
        retries: int = 3,
        skip_if_same: bool = True,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        """Upload a local file, chunking automatically above `chunk_bytes` with SHA-256 verification."""
        log = log_fn or (lambda _msg: None)
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(src)

        local_hash = sha256_file(src)
        size = src.stat().st_size
        if skip_if_same and self.remote_sha256(remote_path) == local_hash:
            log(f"[{self.name}] Reusing unchanged remote file {remote_path} ({size / 1e6:.1f} MB)")
            return

        parent = os.path.dirname(remote_path)
        if parent:
            self.shell(f"mkdir -p {shlex.quote(parent)}", timeout=60)

        if size <= chunk_bytes:
            self._upload_single(src, remote_path, retries=retries, log_fn=log)
        else:
            n_parts = (size + chunk_bytes - 1) // chunk_bytes
            log(f"[{self.name}] Uploading {src.name} ({size / 1e6:.1f} MB in {n_parts} chunks)...")
            remote_parts: list[str] = []
            with tempfile.TemporaryDirectory(prefix="cb_up_") as tmpd:
                with open(src, "rb") as fh:
                    for idx in range(n_parts):
                        chunk = fh.read(chunk_bytes)
                        part_local = Path(tmpd) / f"part_{idx:03d}"
                        part_local.write_bytes(chunk)
                        part_remote = f"{remote_path}.cb_part_{idx:03d}"
                        self._upload_single(part_local, part_remote, retries=retries, log_fn=log)
                        remote_parts.append(part_remote)
            quoted_parts = " ".join(shlex.quote(p) for p in remote_parts)
            q_dst = shlex.quote(remote_path)
            rc, out = self.shell(
                f"cat {quoted_parts} > {q_dst} && rm -f {quoted_parts}",
                timeout=300,
            )
            if rc != 0:
                raise ColabError(f"[{self.name}] Failed to reassemble {remote_path}: {last_meaningful_line(out)}")

        remote_hash = self.remote_sha256(remote_path)
        if remote_hash != local_hash:
            raise ColabError(
                f"[{self.name}] SHA-256 mismatch after uploading {remote_path}: "
                f"local={local_hash[:12]} remote={str(remote_hash)[:12]}"
            )

    def _upload_single(
        self,
        local_path: Path,
        remote_path: str,
        *,
        retries: int,
        log_fn: Callable[[str], None],
    ) -> None:
        last_err = ""
        for attempt in range(1, retries + 1):
            rc, out = self.run_colab("upload", "-s", self.name, str(local_path), remote_path, timeout=600)
            if rc == 0:
                return
            last_err = last_meaningful_line(out)
            if attempt < retries:
                log_fn(f"[{self.name}] Upload retry {attempt}/{retries} for {remote_path}: {last_err}")
                time.sleep(3 * attempt)
        raise ColabError(f"[{self.name}] Upload failed for {remote_path}: {last_err}")

    def download_file(
        self,
        remote_path: str,
        local_path: str | Path,
        *,
        chunk_bytes: int = DOWNLOAD_CHUNK_BYTES,
        retries: int = 3,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        """Download a remote file, chunking automatically above `chunk_bytes` with SHA-256 verification."""
        log = log_fn or (lambda _msg: None)
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)

        q_remote = shlex.quote(remote_path)
        rc, out = self.shell(
            f"if [ ! -f {q_remote} ]; then echo MISSING; exit 2; fi; "
            f"stat -c %s {q_remote}; sha256sum {q_remote} | awk '{{print $1}}'",
            timeout=120,
        )
        if rc != 0:
            raise ColabError(f"[{self.name}] Remote file unavailable {remote_path}: {last_meaningful_line(out)}")
        lines = clean_output(out)
        if len(lines) < 2 or not lines[-2].isdigit():
            raise ColabError(f"[{self.name}] Could not inspect remote file {remote_path}: {out[-200:]}")
        remote_size = int(lines[-2])
        remote_hash = lines[-1].lower()

        tmp_dst = dst.with_suffix(dst.suffix + ".downloading")
        if tmp_dst.exists():
            tmp_dst.unlink()

        try:
            if remote_size <= chunk_bytes:
                self._download_single(remote_path, tmp_dst, retries=retries, log_fn=log)
            else:
                prefix = f"{remote_path}.cb_dl_"
                q_prefix = shlex.quote(prefix)
                split_cmd = (
                    f"rm -f {q_prefix}* && "
                    f"split -b {int(chunk_bytes)} -d -a 3 {q_remote} {q_prefix} && "
                    f"ls -1 {q_prefix}*"
                )
                rc, split_out = self.shell(split_cmd, timeout=300)
                if rc != 0:
                    raise ColabError(f"[{self.name}] Remote split failed for {remote_path}: {last_meaningful_line(split_out)}")
                parts = [ln for ln in clean_output(split_out) if ln.startswith(prefix)]
                if not parts:
                    raise ColabError(f"[{self.name}] No split chunks produced for {remote_path}")
                log(f"[{self.name}] Downloading {os.path.basename(remote_path)} ({remote_size / 1e6:.1f} MB in {len(parts)} chunks)...")
                try:
                    with tempfile.TemporaryDirectory(prefix="cb_dl_") as tmpd, open(tmp_dst, "wb") as out_fh:
                        for idx, rp in enumerate(parts):
                            lp = Path(tmpd) / f"part_{idx:03d}"
                            self._download_single(rp, lp, retries=retries, log_fn=log)
                            with open(lp, "rb") as in_fh:
                                shutil.copyfileobj(in_fh, out_fh)
                finally:
                    self.shell(f"rm -f {q_prefix}*", timeout=120)

            local_hash = sha256_file(tmp_dst)
            if local_hash != remote_hash:
                raise ColabError(
                    f"[{self.name}] SHA-256 mismatch after downloading {remote_path}: "
                    f"local={local_hash[:12]} remote={remote_hash[:12]}"
                )
            os.replace(tmp_dst, dst)
        finally:
            if tmp_dst.exists():
                tmp_dst.unlink(missing_ok=True)

    def _download_single(
        self,
        remote_path: str,
        local_path: Path,
        *,
        retries: int,
        log_fn: Callable[[str], None],
    ) -> None:
        last_err = ""
        for attempt in range(1, retries + 1):
            if local_path.exists():
                local_path.unlink()
            rc, out = self.run_colab("download", "-s", self.name, remote_path, str(local_path), timeout=600)
            if rc == 0 and local_path.is_file():
                return
            last_err = last_meaningful_line(out)
            if attempt < retries:
                log_fn(f"[{self.name}] Download retry {attempt}/{retries} for {remote_path}: {last_err}")
                time.sleep(3 * attempt)
        raise ColabError(f"[{self.name}] Download failed for {remote_path}: {last_err}")


def _looks_like_auth_error(output: str) -> bool:
    low = output.lower()
    return any(frag in low for frag in _AUTH_ERROR_FRAGMENTS)
