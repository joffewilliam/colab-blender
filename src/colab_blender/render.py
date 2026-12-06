"""Multi-worker Cycles GPU frame rendering pipeline on Google Colab.

Splits one `.blend` file or a multi-shot JSON manifest into resumable frame chunks,
distributes them across 1..N Google Colab GPU sessions with isolated `--config`
state files, uploads large scenes in <=14 MB chunks, downloads frame archives in
<=20 MB chunks, validates every frame locally, and guarantees session teardown on
completion, error, or Ctrl+C.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import tarfile
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .colab_client import ColabAuthError, ColabError, ColabSession, last_meaningful_line, parse_gpu_list
from .remote_scripts import DEFAULT_BLENDER_VERSION, REMOTE_RENDER_WORKER_PY, blender_mirror_urls
from .validate import check_frame_file

_TAG_RE = re.compile(r"^(CB_SETUP_OK|CB_SETUP_FAIL|CB_STARTED|CB_START_FAIL|CB_STATUS|CB_PACKED|CB_CLEANED|CB_LOG)\s*(.*)$")
_FRAME_NAME_RE = re.compile(r"^frame_(\d{4,6})\.(png|jpg|jpeg|exr)$", re.IGNORECASE)

_FORMAT_EXT = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "OPEN_EXR": ".exr",
}


@dataclass
class ShotSpec:
    """Description of one renderable `.blend` or Blender Python script shot."""

    shot_id: str
    frames: list[int]
    blend_path: Path | None = None
    script_path: str | None = None
    script_args: list[str] = field(default_factory=list)
    bundle_files: list[tuple[Path, str]] = field(default_factory=list)
    out_subdir: str = ""
    samples: int | None = None
    res_x: int | None = None
    res_y: int | None = None
    adaptive_threshold: float | None = None
    min_samples: int | None = None
    extra_env: dict[str, str] = field(default_factory=dict)


@dataclass
class RenderConfig:
    """Global settings for a `colab-blender render` invocation."""

    shots: list[ShotSpec]
    out_dir: Path
    gpus: list[str]
    workers: int = 1
    chunk_size: int = 8
    sub_workers: int = 1
    prefix: str = "cb-render"
    blender_version: str = DEFAULT_BLENDER_VERSION
    blender_url: str | None = None
    samples: int | None = None
    adaptive_threshold: float | None = None
    min_samples: int | None = None
    res_x: int | None = None
    res_y: int | None = None
    res_percent: int = 100
    image_format: str = "PNG"
    jpeg_quality: int = 95
    denoiser: str = "OPENIMAGEDENOISE"
    denoise_prefilter: str = "ACCURATE"
    allow_cpu: bool = False
    allow_blank: bool = False
    high_mem: bool = False
    acquire_hours: float = 2.0
    retry_seconds: float = 30.0
    primary_wait_minutes: float = 0.0
    probe_threads: int = 1
    max_hours: float = 4.0
    chunk_timeout_s: int = 4 * 3600
    poll_s: float = 30.0
    max_retries: int = 3
    keep_sessions: bool = False
    auth: str | None = None
    state_dir: Path | None = None
    colab_exe: str | None = None


def parse_frames_spec(spec: str | list[int]) -> list[int]:
    """Parse a frame specification into a sorted list of unique frame numbers.

    Accepted string forms:
    - Single frame: `"42"`
    - Inclusive range: `"1..120"` or `"1-120"`
    - Stepped range: `"1..120:2"` or `"1-120:2"`
    - Comma-separated mix: `"1,5,10..20:2,50"`
    """
    if isinstance(spec, list):
        if len(spec) == 2 and all(isinstance(x, int) for x in spec):
            return list(range(spec[0], spec[1] + 1))
        return sorted({int(x) for x in spec})

    frames: set[int] = set()
    for raw_part in str(spec).split(","):
        part = raw_part.strip()
        if not part:
            continue
        step = 1
        if ":" in part:
            part, step_str = part.rsplit(":", 1)
            step = int(step_str.strip())
            if step <= 0:
                raise ValueError(f"Frame step must be positive (got {step})")
        if ".." in part:
            a_str, b_str = part.split("..", 1)
            a, b = int(a_str.strip()), int(b_str.strip())
            if b < a:
                raise ValueError(f"Invalid frame range {part!r}: end < start")
            frames.update(range(a, b + 1, step))
        elif "-" in part and not part.startswith("-"):
            a_str, b_str = part.split("-", 1)
            a, b = int(a_str.strip()), int(b_str.strip())
            if b < a:
                raise ValueError(f"Invalid frame range {part!r}: end < start")
            frames.update(range(a, b + 1, step))
        else:
            frames.add(int(part))
    if not frames:
        raise ValueError(f"Frame specification produced no frames: {spec!r}")
    return sorted(frames)


def load_manifest(manifest_path: str | Path) -> list[ShotSpec]:
    """Load a multi-shot render manifest JSON file."""
    path = Path(manifest_path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    base_dir = path.parent
    raw_shots = data.get("shots")
    if not isinstance(raw_shots, list) or not raw_shots:
        raise ValueError(f"Manifest {path} must define a non-empty 'shots' list.")

    shots: list[ShotSpec] = []
    for idx, entry in enumerate(raw_shots):
        shot_id = str(entry.get("id") or f"shot{idx + 1}")
        frames = parse_frames_spec(entry["frames"])
        blend_val = entry.get("blend")
        blend_path = (base_dir / blend_val).resolve() if blend_val else None
        script_path = entry.get("script")
        if not blend_path and not script_path:
            raise ValueError(f"Shot {shot_id!r} must specify either 'blend' or 'script'.")
        bundle_files: list[tuple[Path, str]] = []
        for item in entry.get("bundle_files") or []:
            if isinstance(item, str):
                src = (base_dir / item).resolve()
                arc = item.replace("\\", "/").lstrip("./")
            else:
                src = (base_dir / item["src"]).resolve()
                arc = str(item["dest"]).replace("\\", "/").lstrip("/")
            bundle_files.append((src, arc))
        shots.append(
            ShotSpec(
                shot_id=shot_id,
                frames=frames,
                blend_path=blend_path,
                script_path=script_path,
                script_args=[str(a) for a in (entry.get("script_args") or [])],
                bundle_files=bundle_files,
                out_subdir=str(entry.get("out_subdir") or ""),
                samples=entry.get("samples"),
                res_x=entry.get("res_x"),
                res_y=entry.get("res_y"),
                adaptive_threshold=entry.get("adaptive_threshold"),
                min_samples=entry.get("min_samples"),
                extra_env={str(k): str(v) for k, v in (entry.get("env") or {}).items()},
            )
        )
    return shots


def frame_filename(frame: int, image_format: str) -> str:
    """Return the canonical frame filename for `frame` and `image_format`."""
    ext = _FORMAT_EXT[image_format.upper()]
    return f"frame_{frame:04d}{ext}"


def shot_output_dir(out_dir: Path, shot: ShotSpec) -> Path:
    return out_dir / shot.out_subdir if shot.out_subdir else out_dir


def build_pending_chunks(
    shots: list[ShotSpec],
    out_dir: Path,
    *,
    chunk_size: int,
    image_format: str,
    expected_size: tuple[int, int] | None = None,
    check_non_blank: bool = True,
) -> list[dict[str, Any]]:
    """Create resumable frame chunks, skipping frames already valid on disk."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    chunks: list[dict[str, Any]] = []
    for shot in shots:
        s_out = shot_output_dir(out_dir, shot)
        s_size = (shot.res_x, shot.res_y) if (shot.res_x and shot.res_y) else expected_size
        todo: list[int] = []
        for fr in shot.frames:
            fp = s_out / frame_filename(fr, image_format)
            if fp.is_file() and check_frame_file(fp, expected_size=s_size, check_non_blank=check_non_blank) is None:
                continue
            todo.append(fr)
        for i in range(0, len(todo), chunk_size):
            chunks.append({"shot": shot, "frames": todo[i : i + chunk_size], "tries": 0})
    return chunks


def _parse_tags(output: str) -> dict[str, str]:
    tagged: dict[str, str] = {}
    for line in output.splitlines():
        match = _TAG_RE.match(line.strip())
        if match:
            tagged[match.group(1)] = match.group(2).strip()
    return tagged


def _exec_worker_fn(
    sess: ColabSession,
    fn_name: str,
    *,
    env: dict[str, str] | None = None,
    timeout: int = 600,
) -> tuple[int, str, dict[str, str]]:
    code = f"exec(open('/content/cb_remote_worker.py').read())\n{fn_name}()\n"
    rc, out = sess.exec_python(code, env=env, timeout=timeout)
    return rc, out, _parse_tags(out)


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> list[str]:
    names: list[str] = []
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            base = os.path.basename(member.name)
            if not _FRAME_NAME_RE.match(base):
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            dst = dest_dir / base
            with open(dst, "wb") as out_fh:
                shutil.copyfileobj(src, out_fh)
            names.append(base)
    return sorted(names)


def _build_shot_bundle(shot: ShotSpec, cache_dir: Path) -> Path:
    bundle_path = cache_dir / f"bundle_{shot.shot_id}.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arc in shot.bundle_files:
            if not src.is_file():
                raise FileNotFoundError(src)
            zf.write(src, arc)
    return bundle_path


def _salvage_session(
    sess: ColabSession,
    worker_py_path: Path,
    cfg: RenderConfig,
    log: Callable[[str], None],
) -> int:
    """Recover finished frames from a reused session before wiping remote output."""
    if len(cfg.shots) != 1:
        # Multi-shot frame numbers can overlap across out_subdirs; skip ambiguous salvage.
        return 0
    shot = cfg.shots[0]
    s_out = shot_output_dir(cfg.out_dir, shot)
    expected_size = (
        (shot.res_x or cfg.res_x, shot.res_y or cfg.res_y)
        if (shot.res_x or cfg.res_x) and (shot.res_y or cfg.res_y)
        else None
    )
    try:
        sess.upload_file(worker_py_path, "/content/cb_remote_worker.py", skip_if_same=False, log_fn=log)
        _rc, _out, tag = _exec_worker_fn(sess, "pack_all", timeout=600)
        if "CB_PACKED" not in tag:
            return 0
        packed = json.loads(tag["CB_PACKED"])
        if packed.get("count", 0) == 0:
            return 0
        with tempfile.TemporaryDirectory(prefix="cb_salvage_") as tmpd:
            local_tar = Path(tmpd) / "salvage.tar"
            sess.download_file(packed["tar"], local_tar, log_fn=log)
            ext_dir = Path(tmpd) / "frames"
            names = _safe_extract_tar(local_tar, ext_dir)
            s_out.mkdir(parents=True, exist_ok=True)
            kept = 0
            for name in names:
                dst = s_out / name
                if dst.exists():
                    continue
                src = ext_dir / name
                if check_frame_file(src, expected_size=expected_size, check_non_blank=not cfg.allow_blank) is None:
                    os.replace(src, dst)
                    kept += 1
            if kept:
                log(f"[{sess.name}] Salvaged {kept} finished frames from reused session.")
            return kept
    except Exception as exc:  # noqa: BLE001
        log(f"[{sess.name}] Salvage skipped: {exc}")
        return 0


def _setup_worker(
    sess: ColabSession,
    worker_py_path: Path,
    worker_index: int,
    cfg: RenderConfig,
    log: Callable[[str], None],
) -> tuple[bool, dict[str, Any] | str]:
    sess.upload_file(worker_py_path, "/content/cb_remote_worker.py", skip_if_same=False, log_fn=log)
    urls = blender_mirror_urls(cfg.blender_version, worker_index=worker_index, custom_url=cfg.blender_url)
    env = {
        "CB_BLENDER_VERSION": cfg.blender_version,
        "CB_BLENDER_URLS": json.dumps(urls),
        "CB_REQUIRE_GPU": "0" if (cfg.allow_cpu or cfg.gpus == ["CPU"]) else "1",
    }
    tag: dict[str, str] = {}
    out = ""
    for _ in range(3):
        _rc, out, tag = _exec_worker_fn(sess, "setup", env=env, timeout=900)
        if "CB_SETUP_OK" in tag or "CB_SETUP_FAIL" in tag:
            break
    if "CB_SETUP_OK" not in tag:
        return False, tag.get("CB_SETUP_FAIL") or last_meaningful_line(out) or "setup failed"
    info = json.loads(tag["CB_SETUP_OK"])
    log(f"[{sess.name}] Ready: {info.get('blender')} | {info.get('gpu') or 'CPU'} ({info.get('seconds')}s)")
    return True, info


def _run_chunk(
    sess: ColabSession,
    chunk: dict[str, Any],
    uploaded_assets: set[str],
    bundle_cache: Path,
    cfg: RenderConfig,
    log: Callable[[str], None],
) -> tuple[bool, str, str | None]:
    shot: ShotSpec = chunk["shot"]
    frames: list[int] = chunk["frames"]
    job = f"{shot.shot_id}_{frames[0]:04d}_{frames[-1]:04d}"

    remote_blend: str | None = None
    if shot.blend_path is not None:
        remote_blend = f"/content/cb_work/{shot.shot_id}_{shot.blend_path.name}"
        if remote_blend not in uploaded_assets:
            sess.upload_file(shot.blend_path, remote_blend, skip_if_same=True, log_fn=log)
            uploaded_assets.add(remote_blend)

    if shot.bundle_files:
        bundle_key = f"bundle:{shot.shot_id}"
        if bundle_key not in uploaded_assets:
            local_zip = _build_shot_bundle(shot, bundle_cache)
            remote_zip = f"/content/cb_bundle_{shot.shot_id}.zip"
            sess.upload_file(local_zip, remote_zip, skip_if_same=True, log_fn=log)
            rc_u, out_u = sess.shell(
                f"mkdir -p /content/cb_work && python3 -c \"import zipfile; zipfile.ZipFile({remote_zip!r}).extractall('/content/cb_work')\"",
                timeout=300,
            )
            if rc_u != 0:
                return False, f"bundle extract failed: {last_meaningful_line(out_u)}", "infra"
            uploaded_assets.add(bundle_key)

    res_x = shot.res_x or cfg.res_x
    res_y = shot.res_y or cfg.res_y
    expected_size = (res_x, res_y) if (res_x and res_y) else None

    job_spec = {
        "job": job,
        "blender_version": cfg.blender_version,
        "blend_path": remote_blend,
        "script_path": f"/content/cb_work/{shot.script_path}" if shot.script_path else None,
        "script_args": shot.script_args,
        "frames": frames,
        "sub_workers": cfg.sub_workers,
        "chunk_timeout_s": cfg.chunk_timeout_s,
        "require_gpu": not (cfg.allow_cpu or cfg.gpus == ["CPU"]),
        "samples": shot.samples if shot.samples is not None else cfg.samples,
        "adaptive_threshold": (
            shot.adaptive_threshold if shot.adaptive_threshold is not None else cfg.adaptive_threshold
        ),
        "min_samples": shot.min_samples if shot.min_samples is not None else cfg.min_samples,
        "res_x": res_x,
        "res_y": res_y,
        "res_percent": cfg.res_percent,
        "image_format": cfg.image_format.upper(),
        "jpeg_quality": cfg.jpeg_quality,
        "denoiser": cfg.denoiser.upper(),
        "denoise_prefilter": cfg.denoise_prefilter.upper(),
        "extra_env": shot.extra_env,
    }

    rc, out, tag = _exec_worker_fn(sess, "start", env={"CB_JOB_SPEC": json.dumps(job_spec)}, timeout=180)
    if "CB_STARTED" not in tag:
        return False, f"start failed (rc={rc}): {tag.get('CB_START_FAIL') or last_meaningful_line(out)}", "infra"

    t0 = time.time()
    seen = 0
    st: dict[str, Any] = {}
    poll_misses = 0
    while True:
        time.sleep(cfg.poll_s)
        rc, out, tag = _exec_worker_fn(sess, "status", env={"CB_JOB": job}, timeout=120)
        if "CB_STATUS" not in tag:
            poll_misses += 1
            if ("not found" in out.lower() or "404" in out) and not sess.exists():
                return False, "session lost", "lost"
            if poll_misses >= 6:
                return False, f"status polling failed {poll_misses} times: {last_meaningful_line(out)}", "lost"
            log(f"[{sess.name}] {job}: status retry ({poll_misses}/6): {last_meaningful_line(out)}")
            continue
        poll_misses = 0
        st = json.loads(tag["CB_STATUS"])
        if len(st["frames"]) != seen:
            seen = len(st["frames"])
            tail_hint = f" | {st['tail'][-1]}" if st.get("tail") else ""
            log(f"[{sess.name}] {job}: {seen}/{len(frames)} frames ({time.time() - t0:.0f}s){tail_hint}")
        if not st["known"]:
            return False, "remote kernel restarted or lost job state", "lost"
        if not st["running"]:
            break
        if time.time() - t0 > cfg.chunk_timeout_s + 300:
            return False, "chunk exceeded timeout", None

    elapsed = time.time() - t0
    if st.get("rc") != 0 or len(st.get("frames", [])) != len(frames):
        _, _, log_tag = _exec_worker_fn(sess, "log_tail", env={"CB_JOB": job}, timeout=120)
        tail_lines = json.loads(log_tag.get("CB_LOG", "[]"))
        if tail_lines:
            log(f"[{sess.name}] {job} log tail:\n    " + "\n    ".join(tail_lines[-25:]))
        return False, f"blender rc={st.get('rc')}, rendered {len(st.get('frames', []))}/{len(frames)} frames", None

    rc, out, tag = _exec_worker_fn(sess, "pack", env={"CB_JOB": job}, timeout=600)
    if "CB_PACKED" not in tag:
        return False, f"pack failed: {last_meaningful_line(out)}", "infra"
    packed = json.loads(tag["CB_PACKED"])

    s_out = shot_output_dir(cfg.out_dir, shot)
    with tempfile.TemporaryDirectory(prefix=f"cb_dl_{job}_") as tmpd:
        local_tar = Path(tmpd) / f"{job}.tar"
        try:
            sess.download_file(packed["tar"], local_tar, log_fn=log)
        except ColabError as exc:
            return False, str(exc), "infra"
        ext_dir = Path(tmpd) / "frames"
        names = _safe_extract_tar(local_tar, ext_dir)
        bad: list[str] = []
        for name in names:
            reason = check_frame_file(
                ext_dir / name,
                expected_size=expected_size,
                check_non_blank=not cfg.allow_blank,
            )
            if reason:
                bad.append(f"{name}: {reason}")
        if bad or len(names) != len(frames):
            return False, f"frame verification failed ({len(names)}/{len(frames)}): {bad[:4]}", None

        s_out.mkdir(parents=True, exist_ok=True)
        for name in names:
            os.replace(ext_dir / name, s_out / name)

    _exec_worker_fn(sess, "cleanup", env={"CB_JOB": job}, timeout=120)
    return True, f"{len(names)} frames in {elapsed:.1f}s ({elapsed / max(1, len(names)):.2f}s/f)", None


def run_render(
    cfg: RenderConfig,
    *,
    session_factory: Callable[[str], ColabSession] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute a multi-worker Blender Cycles render job on Google Colab."""
    print_lock = threading.Lock()

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        if log_fn:
            log_fn(line)
        else:
            with print_lock:
                print(line, flush=True)

    for shot in cfg.shots:
        if shot.blend_path and not shot.blend_path.is_file():
            raise FileNotFoundError(shot.blend_path)
        for src, _arc in shot.bundle_files:
            if not src.is_file():
                raise FileNotFoundError(src)

    expected_size = (cfg.res_x, cfg.res_y) if (cfg.res_x and cfg.res_y) else None
    chunks = build_pending_chunks(
        cfg.shots,
        cfg.out_dir,
        chunk_size=cfg.chunk_size,
        image_format=cfg.image_format,
        expected_size=expected_size,
        check_non_blank=not cfg.allow_blank,
    )
    total_frames = sum(len(c["frames"]) for c in chunks)
    if total_frames == 0:
        log(f"All frames already exist and pass validation in {cfg.out_dir}.")
        return {"seconds": 0, "missing_frames": 0, "workers": {}, "out_dir": str(cfg.out_dir)}

    worker_count = min(cfg.workers, len(chunks))
    log(
        f"Rendering {total_frames} frames in {len(chunks)} chunks across {worker_count} worker(s) "
        f"(GPUs: {','.join(cfg.gpus)}) -> {cfg.out_dir}"
    )

    work_q: queue.Queue[dict[str, Any]] = queue.Queue()
    for ch in chunks:
        work_q.put(ch)

    deadline = time.time() + cfg.acquire_hours * 3600.0
    stop_event = threading.Event()
    stats: dict[str, dict[str, Any]] = {}
    auth_error: list[BaseException] = []

    with tempfile.TemporaryDirectory(prefix="cb_run_") as tmp_root:
        tmp_dir = Path(tmp_root)
        worker_py = tmp_dir / "cb_remote_worker.py"
        worker_py.write_text(REMOTE_RENDER_WORKER_PY, encoding="utf-8")
        bundle_cache = tmp_dir / "bundles"
        bundle_cache.mkdir(parents=True, exist_ok=True)

        def make_session(name: str) -> ColabSession:
            if session_factory is not None:
                return session_factory(name)
            return ColabSession(
                name,
                colab_exe=cfg.colab_exe,
                auth=cfg.auth,
                state_dir=cfg.state_dir,
            )

        def worker_loop(worker_idx: int) -> None:
            name = f"{cfg.prefix}-{worker_idx + 1}"
            sess = make_session(name)
            st = stats.setdefault(name, {"gpu": None, "chunks": 0, "frames": 0, "render_s": 0.0, "errors": []})
            uploaded_assets: set[str] = set()
            try:
                if work_q.empty():
                    return
                if not sess.acquire(
                    cfg.gpus,
                    deadline=deadline,
                    stop_event=stop_event,
                    high_mem=cfg.high_mem,
                    retry_sleep_s=cfg.retry_seconds,
                    primary_wait_minutes=cfg.primary_wait_minutes,
                    probe_threads=cfg.probe_threads,
                    max_hours=cfg.max_hours,
                    log_fn=log,
                ):
                    st["errors"].append("no session acquired")
                    return

                st["gpu"] = sess.gpu
                if sess.reused:
                    st["salvaged"] = _salvage_session(sess, worker_py, cfg, log)

                ok, info = _setup_worker(sess, worker_py, worker_idx, cfg, log)
                if not ok:
                    log(f"[{name}] Setup failed: {info}")
                    st["errors"].append(str(info))
                    return
                st["setup"] = info

                infra_streak = 0
                while not stop_event.is_set():
                    try:
                        ch = work_q.get_nowait()
                    except queue.Empty:
                        break
                    shot: ShotSpec = ch["shot"]
                    s_out = shot_output_dir(cfg.out_dir, shot)
                    ch["frames"] = [
                        f for f in ch["frames"] if not (s_out / frame_filename(f, cfg.image_format)).is_file()
                    ]
                    if not ch["frames"]:
                        continue

                    ch["tries"] += 1
                    t0 = time.time()
                    ok, msg, kind = _run_chunk(sess, ch, uploaded_assets, bundle_cache, cfg, log)
                    if kind == "infra":
                        ch["tries"] -= 1
                        infra_streak += 1
                        if infra_streak >= 3:
                            log(f"[{name}] Three consecutive transfer/infra errors; replacing session.")
                            kind = "lost"
                    elif ok or kind is None:
                        infra_streak = 0

                    if ok:
                        st["chunks"] += 1
                        st["frames"] += len(ch["frames"])
                        st["render_s"] += time.time() - t0
                        log(f"[{name}] Done {shot.shot_id} {ch['frames'][0]}..{ch['frames'][-1]}: {msg}")
                    else:
                        st["errors"].append(f"{shot.shot_id} {ch['frames'][0]}..{ch['frames'][-1]}: {msg}")
                        log(f"[{name}] Failed {shot.shot_id} (try {ch['tries']}): {msg}")
                        if ch["tries"] < cfg.max_retries:
                            work_q.put(ch)
                        if kind == "lost":
                            sess.stop(cancel_guard=True, log_fn=log)
                            uploaded_assets.clear()
                            if work_q.empty() or not sess.acquire(
                                cfg.gpus,
                                deadline=deadline,
                                stop_event=stop_event,
                                high_mem=cfg.high_mem,
                                retry_sleep_s=cfg.retry_seconds,
                                primary_wait_minutes=cfg.primary_wait_minutes,
                                probe_threads=cfg.probe_threads,
                                max_hours=cfg.max_hours,
                                log_fn=log,
                            ):
                                break
                            st["gpu"] = sess.gpu
                            ok, info = _setup_worker(sess, worker_py, worker_idx, cfg, log)
                            if not ok:
                                st["errors"].append(str(info))
                                break
                            infra_streak = 0
            except ColabAuthError as exc:
                auth_error.append(exc)
                stop_event.set()
            finally:
                if cfg.keep_sessions and sess.alive:
                    log(
                        f"[{name}] Keeping session alive (guard stops it after {cfg.max_hours}h). "
                        f"Stop now with: colab-blender stop {name}"
                    )
                elif sess.alive or sess.gpu:
                    sess.stop(cancel_guard=True, log_fn=log)

        t_start = time.time()
        threads: list[threading.Thread] = []
        for idx in range(worker_count):
            th = threading.Thread(target=worker_loop, args=(idx,), daemon=False)
            th.start()
            threads.append(th)
            if idx + 1 < worker_count:
                time.sleep(2.0)

        try:
            for th in threads:
                th.join()
        except KeyboardInterrupt:
            log("Interrupted: waiting for workers to stop their Colab sessions...")
            stop_event.set()
            for th in threads:
                th.join()

    if auth_error:
        raise auth_error[0]

    remaining = build_pending_chunks(
        cfg.shots,
        cfg.out_dir,
        chunk_size=10**6,
        image_format=cfg.image_format,
        expected_size=expected_size,
        check_non_blank=not cfg.allow_blank,
    )
    missing = sum(len(c["frames"]) for c in remaining)
    summary = {
        "seconds": round(time.time() - t_start, 1),
        "missing_frames": missing,
        "out_dir": str(cfg.out_dir),
        "workers": stats,
    }
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = cfg.out_dir / "render_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log(f"Finished in {summary['seconds']}s; missing frames: {missing}. Summary: {summary_path}")
    return summary
