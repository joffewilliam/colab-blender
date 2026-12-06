"""Run headless Blender Python scripts on a Google Colab VM and sync outputs back.

Supports procedural modeling, texture baking, rigging, validation checks, and still
renders without stressing the local PC. Preserves relative project paths on the VM,
uploads optional Blender extensions, collects every created or modified file along
with per-step logs, and always releases the VM unless `--keep` is passed.
"""

from __future__ import annotations

import datetime
import io
import os
import shlex
import shutil
import tarfile
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .colab_client import ColabError, ColabSession, last_meaningful_line
from .remote_scripts import (
    APT_HEADLESS_LIBS,
    DEFAULT_BLENDER_VERSION,
    REMOTE_SCRIPT_RUNNER_SH,
    blender_major_minor,
    blender_mirror_urls,
)


@dataclass
class ExecConfig:
    """Configuration for `colab-blender exec`."""

    project_root: Path
    runs: list[str]
    gpus: list[str]
    out_dir: Path
    inputs: list[str] = field(default_factory=list)
    extras: list[tuple[Path, str]] = field(default_factory=list)
    extensions: list[Path] = field(default_factory=list)
    blend_rel: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    session_name: str = "cb-exec"
    blender_version: str = DEFAULT_BLENDER_VERSION
    blender_url: str | None = None
    high_mem: bool = False
    acquire_hours: float = 1.0
    retry_seconds: float = 30.0
    primary_wait_minutes: float = 0.0
    probe_threads: int = 1
    max_hours: float = 3.0
    poll_s: float = 15.0
    keep_session: bool = False
    apply_outputs: bool = True
    auth: str | None = None
    state_dir: Path | None = None
    colab_exe: str | None = None


def _add_tar_bytes(tar: tarfile.TarFile, arcname: str, data: bytes, mode: int = 0o644) -> None:
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    info.mode = mode
    tar.addfile(info, io.BytesIO(data))


def _resolve_input_files(project_root: Path, rel_paths: list[str]) -> list[tuple[Path, str]]:
    """Expand relative file and directory paths under `project_root`."""
    collected: dict[str, Path] = {}
    root = project_root.resolve()
    for rel in rel_paths:
        target = (root / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Input path {rel!r} escapes project root {root}; use --extra instead.") from exc
        if not target.exists():
            raise FileNotFoundError(target)
        if target.is_file():
            collected[target.relative_to(root).as_posix()] = target
        else:
            for item in sorted(target.rglob("*")):
                if item.is_file() and "__pycache__" not in item.parts and item.suffix != ".pyc":
                    collected[item.relative_to(root).as_posix()] = item
    return [(path, rel) for rel, path in sorted(collected.items())]


def pack_exec_archive(
    archive_path: Path,
    *,
    project_root: Path,
    runs: list[str],
    inputs: list[str],
    extras: list[tuple[Path, str]],
    blend_rel: str | None = None,
) -> int:
    """Create the `.tar.gz` uploaded to `/content/cb_inputs.tgz`. Returns file count."""
    all_rel = list(inputs)
    for run_line in runs:
        script_rel = run_line.strip().split()[0]
        all_rel.append(script_rel)
    if blend_rel:
        all_rel.append(blend_rel)

    files = _resolve_input_files(project_root, all_rel)
    seen_arcs: set[str] = set()
    with tarfile.open(archive_path, "w:gz") as tar:
        for src, rel in files:
            arc = f"cb_project/{rel}"
            if arc not in seen_arcs:
                tar.add(src, arcname=arc)
                seen_arcs.add(arc)
        for local_src, dest_rel in extras:
            src_p = Path(local_src).resolve()
            if not src_p.is_file():
                raise FileNotFoundError(src_p)
            clean_rel = dest_rel.replace("\\", "/").lstrip("/")
            arc = f"cb_project/{clean_rel}"
            tar.add(src_p, arcname=arc)
            seen_arcs.add(arc)
        _add_tar_bytes(tar, "cb_runs.txt", ("\n".join(runs) + "\n").encode("utf-8"))
        _add_tar_bytes(
            tar,
            "cb_job.sh",
            REMOTE_SCRIPT_RUNNER_SH.replace("\r\n", "\n").encode("utf-8"),
            mode=0o755,
        )
    return len(seen_arcs)


def pack_extension_dir(ext_dir: Path, zip_path: Path) -> str:
    """Pack a local Blender extension folder into a zip archive (excluding `__pycache__`)."""
    src = ext_dir.resolve()
    if not src.is_dir():
        raise FileNotFoundError(src)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(src.rglob("*")):
            if item.is_file() and "__pycache__" not in item.parts and item.suffix != ".pyc":
                zf.write(item, item.relative_to(src).as_posix())
    return src.name


def _safe_extract_tgz(archive: Path, dest_dir: Path) -> None:
    """Extract a `.tgz` archive while blocking path traversal on Python 3.10+."""
    dest = dest_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            try:
                target.relative_to(dest)
            except ValueError as exc:
                raise ValueError(f"Refused unsafe archive member {member.name!r}") from exc
            if member.issym() or member.islnk():
                raise ValueError(f"Refused symlink archive member {member.name!r}")
        try:
            tar.extractall(dest, filter="data")
        except TypeError:
            tar.extractall(dest)


def _setup_exec_vm(
    sess: ColabSession,
    cfg: ExecConfig,
    tmp_dir: Path,
    log: Callable[[str], None],
) -> None:
    major_minor = blender_major_minor(cfg.blender_version)
    blender_dir = f"/content/cb_blender/{cfg.blender_version}"

    for ext_dir in cfg.extensions:
        ext_zip = tmp_dir / f"ext_{ext_dir.name}.zip"
        ext_name = pack_extension_dir(ext_dir, ext_zip)
        remote_zip = f"/content/cb_ext_{ext_name}.zip"
        remote_ext = f"/root/.config/blender/{major_minor}/extensions/blender_org/{ext_name}"
        sess.upload_file(ext_zip, remote_zip, skip_if_same=True, log_fn=log)
        rc, out = sess.shell(
            f"mkdir -p {shlex.quote(remote_ext)} && "
            f"python3 -c \"import zipfile; zipfile.ZipFile({remote_zip!r}).extractall({remote_ext!r})\"",
            timeout=300,
        )
        if rc != 0:
            raise ColabError(f"Failed to install extension {ext_name}: {last_meaningful_line(out)}")

    urls = blender_mirror_urls(cfg.blender_version, custom_url=cfg.blender_url)
    quoted_urls = " ".join(shlex.quote(u) for u in urls)
    apt_libs = " ".join(APT_HEADLESS_LIBS)
    install_cmd = (
        "set -e; "
        f"if [ ! -x \"$(cat /content/cb_blender_path 2>/dev/null)\" ]; then "
        "apt-get -qq update >/dev/null 2>&1 || true; "
        f"apt-get -y -qq install {apt_libs} >/dev/null 2>&1 || true; "
        f"for u in {quoted_urls}; do "
        "curl -fsSL --retry 3 -A Mozilla/5.0 -o /content/cb_blender.tar.xz \"$u\" && break; "
        "done; "
        f"mkdir -p {shlex.quote(blender_dir)} && "
        f"tar -xf /content/cb_blender.tar.xz -C {shlex.quote(blender_dir)} && "
        "rm -f /content/cb_blender.tar.xz; "
        f"find {shlex.quote(blender_dir)} -maxdepth 2 -name blender -type f -perm -u+x | head -1 > /content/cb_blender_path; "
        "fi; "
        "$(cat /content/cb_blender_path) --version | head -1; "
        "nproc; "
        "nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo CPU"
    )
    rc, out = sess.shell(install_cmd, timeout=1200)
    if rc != 0:
        raise ColabError(f"Blender setup failed on {sess.name}: {last_meaningful_line(out)}")
    summary = " | ".join(ln.strip() for ln in out.splitlines() if ln.strip())[-240:]
    log(f"[{sess.name}] Ready: {summary}")


def run_exec(
    cfg: ExecConfig,
    *,
    session_factory: Callable[[str], ColabSession] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run one or more Blender Python scripts on a Google Colab VM."""
    log = log_fn or (lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True))

    if not cfg.runs:
        raise ValueError("At least one --run script is required.")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_out = cfg.out_dir / stamp
    run_out.mkdir(parents=True, exist_ok=True)

    sess = (
        session_factory(cfg.session_name)
        if session_factory is not None
        else ColabSession(
            cfg.session_name,
            colab_exe=cfg.colab_exe,
            auth=cfg.auth,
            state_dir=cfg.state_dir,
        )
    )

    started = time.monotonic()
    exit_code = 3
    changed_files: list[str] = []
    status = "failed"

    try:
        deadline = time.time() + cfg.acquire_hours * 3600.0
        if not sess.acquire(
            cfg.gpus,
            deadline=deadline,
            high_mem=cfg.high_mem,
            retry_sleep_s=cfg.retry_seconds,
            primary_wait_minutes=cfg.primary_wait_minutes,
            probe_threads=cfg.probe_threads,
            max_hours=cfg.max_hours,
            log_fn=log,
        ):
            raise ColabError(f"Could not reserve a Colab session ({','.join(cfg.gpus)}).")

        with tempfile.TemporaryDirectory(prefix="cb_exec_") as tmp_root:
            tmp_dir = Path(tmp_root)
            _setup_exec_vm(sess, cfg, tmp_dir, log)

            inputs_tgz = tmp_dir / "cb_inputs.tgz"
            count = pack_exec_archive(
                inputs_tgz,
                project_root=cfg.project_root,
                runs=cfg.runs,
                inputs=cfg.inputs,
                extras=cfg.extras,
                blend_rel=cfg.blend_rel,
            )
            log(f"[{sess.name}] Packed {count} file(s) ({inputs_tgz.stat().st_size / 1e6:.1f} MB)")
            sess.upload_file(inputs_tgz, "/content/cb_inputs.tgz", skip_if_same=False, log_fn=log)

        run_env = dict(cfg.env)
        run_env["CB_MAX_SECONDS"] = str(max(60, int(cfg.max_hours * 3600)))
        if cfg.blend_rel:
            run_env["CB_BLEND_FILE"] = cfg.blend_rel.replace("\\", "/")

        launch_cmd = (
            "rm -rf /content/cb_project /content/cb_out /content/cb_out.tgz /content/cb_out_files.tgz && "
            "mkdir -p /content/cb_project && "
            "tar -xzf /content/cb_inputs.tgz -C /content && "
            "nohup setsid bash /content/cb_job.sh > /content/cb_job.log 2>&1 < /dev/null & echo STARTED"
        )
        rc, out = sess.shell(launch_cmd, env=run_env, timeout=180)
        if rc != 0 or "STARTED" not in out:
            raise ColabError(f"Failed to start remote script runner: {last_meaningful_line(out)}")
        log(f"[{sess.name}] Started {len(cfg.runs)} Blender step(s): {' ; '.join(cfg.runs)}")

        status = "running"
        misses = 0
        last_progress = ""
        while status == "running":
            time.sleep(cfg.poll_s)
            rc, out = sess.shell(
                "cat /content/cb_out/final 2>/dev/null || cat /content/cb_out/status 2>/dev/null || echo missing; "
                "cat /content/cb_out/current 2>/dev/null; tail -n 2 /content/cb_out/runs.log 2>/dev/null",
                timeout=120,
            )
            words = out.split()
            if rc != 0 or not words:
                misses += 1
                if misses >= 10:
                    raise ColabError(f"Lost Colab session during polling: {last_meaningful_line(out)}")
                continue
            misses = 0
            status = words[0]
            if status == "missing":
                _, jlog = sess.shell("tail -n 30 /content/cb_job.log", timeout=60)
                raise ColabError(f"Remote job did not start:\n{jlog}")
            if status in ("done", "failed"):
                _, fin = sess.shell("cat /content/cb_out/final 2>/dev/null || echo packing", timeout=60)
                if "packing" in fin:
                    status = "running"
            progress = " ".join(out.splitlines()[1:]).strip()
            if progress and progress != last_progress:
                log(f"[{sess.name}] {(time.monotonic() - started) / 60:4.1f}m: {progress}")
                last_progress = progress

        local_tgz = run_out / "cb_out.tgz"
        sess.download_file("/content/cb_out.tgz", local_tgz, log_fn=log)
        _safe_extract_tgz(local_tgz, run_out)
        local_tgz.unlink(missing_ok=True)

        files_tgz = run_out / "cb_out_files.tgz"
        files_dir = run_out / "files"
        files_dir.mkdir(exist_ok=True)
        if files_tgz.is_file():
            _safe_extract_tgz(files_tgz, files_dir)
            files_tgz.unlink(missing_ok=True)

        changed_files = sorted(
            p.relative_to(files_dir).as_posix() for p in files_dir.rglob("*") if p.is_file()
        )
        runs_log = run_out / "cb_out" / "runs.log"
        if runs_log.is_file():
            log(runs_log.read_text(encoding="utf-8", errors="replace").strip())
        log(f"[{sess.name}] {len(changed_files)} file(s) written; archive saved in {run_out}")

        if cfg.apply_outputs and changed_files:
            for rel in changed_files:
                dst = cfg.project_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(files_dir / rel, dst)
            log(f"[{sess.name}] Applied {len(changed_files)} output file(s) into {cfg.project_root}")

        if status == "failed":
            logs = sorted((run_out / "cb_out" / "logs").glob("*.log"))
            if logs:
                tail = logs[-1].read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
                log(f"--- tail of {logs[-1].name} ---\n" + "\n".join(tail))
            exit_code = 1
        else:
            exit_code = 0
    finally:
        if cfg.keep_session and sess.alive:
            log(
                f"[{sess.name}] Keeping session alive (guard stops it after {cfg.max_hours}h). "
                f"Stop now with: colab-blender stop {sess.name}"
            )
        elif sess.alive or sess.gpu:
            sess.stop(cancel_guard=True, log_fn=log)

    return {
        "exit_code": exit_code,
        "status": status,
        "out_dir": str(run_out),
        "changed_files": changed_files,
        "seconds": round(time.monotonic() - started, 1),
    }
