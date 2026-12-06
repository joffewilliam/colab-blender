"""Command-line interface for `colab-blender`."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .colab_client import ColabAuthError, ColabError, ColabSession, find_colab_binary, parse_gpu_list
from .config import (
    GPU_PRESETS,
    MAX_HOURS_PRESETS,
    MAX_SAFE_PROBE_THREADS,
    MIN_RETRY_SECONDS,
    PRIMARY_WAIT_PRESETS,
    RETRY_PRESETS,
    UserDefaults,
    defaults_path,
    format_gpu_table,
    load_defaults,
    reset_defaults,
    save_defaults,
)
from .doctor import run_doctor
from .guard import DEFAULT_STATE_DIR, list_guards, stop_guard
from .pack import pack_blend
from .remote_scripts import DEFAULT_BLENDER_VERSION
from .render import RenderConfig, ShotSpec, load_manifest, parse_frames_spec, run_render
from .run_script import ExecConfig, run_exec


def _add_common_colab_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--auth",
        choices=("oauth2", "adc"),
        default=None,
        help="Override `google-colab-cli` auth provider (`oauth2` or `adc`).",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help=f"Directory for isolated per-worker session configs, defaults, and guard PIDs (default: {DEFAULT_STATE_DIR}).",
    )


def _prompt_choice(title: str, options: list[tuple[str, str]], default_index: int = 0) -> str:
    """Prompt the user to pick one numbered option from stdin."""
    print(f"\n{title}")
    for idx, (_val, label) in enumerate(options, start=1):
        marker = " (default)" if idx - 1 == default_index else ""
        print(f"  {idx}. {label}{marker}")
    while True:
        raw = input(f"Select 1-{len(options)} [{default_index + 1}]: ").strip()
        if not raw:
            return options[default_index][0]
        if raw.isdigit():
            choice = int(raw)
            if 1 <= choice <= len(options):
                return options[choice - 1][0]
        print(f"Enter a number from 1 to {len(options)}.")


def _cmd_configure(args: argparse.Namespace) -> int:
    if args.reset:
        removed = reset_defaults(state_dir=args.state_dir)
        print("Reset saved defaults." if removed else "No saved defaults file existed.")
        return 0

    current = load_defaults(state_dir=args.state_dir)

    if args.show:
        p = defaults_path(args.state_dir)
        status = f"Saved defaults ({p}):" if p.is_file() else f"Built-in defaults (no saved file at {p}):"
        print(status)
        print(json.dumps(asdict(current), indent=2))
        print()
        print(format_gpu_table())
        return 0

    provided = {
        "gpu": args.gpu is not None,
        "retry_seconds": args.retry_seconds is not None,
        "probe_threads": args.probe_threads is not None,
        "primary_wait_minutes": args.primary_wait_minutes is not None,
        "max_hours": args.max_hours is not None,
        "workers": args.workers is not None,
        "blender_version": args.blender_version is not None,
        "auth": args.auth is not None,
    }
    any_flag_passed = any(provided.values())

    updated = UserDefaults(
        gpu=args.gpu if provided["gpu"] else current.gpu,
        retry_seconds=args.retry_seconds if provided["retry_seconds"] else current.retry_seconds,
        probe_threads=args.probe_threads if provided["probe_threads"] else current.probe_threads,
        primary_wait_minutes=(
            args.primary_wait_minutes if provided["primary_wait_minutes"] else current.primary_wait_minutes
        ),
        max_hours=args.max_hours if provided["max_hours"] else current.max_hours,
        workers=args.workers if provided["workers"] else current.workers,
        blender_version=args.blender_version if provided["blender_version"] else current.blender_version,
        auth=args.auth if provided["auth"] else current.auth,
    )

    interactive = args.interactive or not any_flag_passed
    if interactive:
        if not provided["gpu"]:
            print(format_gpu_table())
            gpu_options = list(GPU_PRESETS)
            default_idx = next((i for i, (v, _) in enumerate(gpu_options) if v == updated.gpu), 0)
            updated.gpu = _prompt_choice("Target GPU and fallback order:", gpu_options, default_index=default_idx)

        if not provided["retry_seconds"]:
            retry_options = [(str(sec), f"{sec} seconds between retries on 503 Service Unavailable") for sec in RETRY_PRESETS]
            default_idx = next((i for i, sec in enumerate(RETRY_PRESETS) if float(sec) == updated.retry_seconds), 0)
            updated.retry_seconds = float(
                _prompt_choice("Retry interval when GPU capacity is unavailable:", retry_options, default_index=default_idx)
            )

        if not provided["probe_threads"]:
            probe_options = [
                ("1", "1 probe thread (safest; zero duplicate-VM risk; recommended for L4/T4)"),
                ("2", "2 staggered probe threads (recommended for scarce G4; auto-stops any extra VM)"),
                ("3", "3 staggered probe threads (upper safe cap; fastest grab, higher 429 risk)"),
            ]
            default_idx = max(0, min(len(probe_options) - 1, updated.probe_threads - 1))
            updated.probe_threads = int(
                _prompt_choice(
                    f"Concurrent acquisition probes per worker (safe cap: {MAX_SAFE_PROBE_THREADS}):",
                    probe_options,
                    default_index=default_idx,
                )
            )

        gpus_selected = parse_gpu_list(updated.gpu)
        if not provided["primary_wait_minutes"] and len(gpus_selected) > 1:
            wait_options = [
                (str(m), "0 minutes (fall back immediately on first 503)" if m == 0 else f"{m} minutes on {gpus_selected[0]} before falling back")
                for m in PRIMARY_WAIT_PRESETS
            ]
            default_idx = next((i for i, m in enumerate(PRIMARY_WAIT_PRESETS) if float(m) == updated.primary_wait_minutes), 0)
            updated.primary_wait_minutes = float(
                _prompt_choice(f"Wait window for primary GPU ({gpus_selected[0]}) before fallback:", wait_options, default_index=default_idx)
            )

        if not provided["max_hours"]:
            hours_options = [(str(h), f"{h} hours (detached local watchdog auto-stops VM)") for h in MAX_HOURS_PRESETS]
            default_idx = next((i for i, h in enumerate(MAX_HOURS_PRESETS) if float(h) == updated.max_hours), 1)
            updated.max_hours = float(
                _prompt_choice("Safety watchdog limit (--max-hours):", hours_options, default_index=default_idx)
            )

    saved_to = save_defaults(updated, state_dir=args.state_dir)
    print(f"Saved defaults to {saved_to}:")
    print(json.dumps(asdict(updated), indent=2))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    defaults = load_defaults(state_dir=args.state_dir)
    auth = args.auth if args.auth is not None else defaults.auth
    return run_doctor(auth=auth, state_dir=args.state_dir)


def _cmd_pack(args: argparse.Namespace) -> int:
    out = pack_blend(args.input_blend, args.output_blend, blender_exe=args.blender)
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"Packed {args.input_blend} -> {out} ({size_mb:.2f} MB)")
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    if args.manifest and args.blend:
        raise ValueError("Pass either a positional `.blend` path or `--manifest`, not both.")
    if not args.manifest and not args.blend:
        raise ValueError("Specify a `.blend` path or `--manifest <file.json>`.")

    defaults = load_defaults(state_dir=args.state_dir)

    if args.manifest:
        shots = load_manifest(args.manifest)
    else:
        if not args.frames:
            raise ValueError("`--frames` is required when rendering a single `.blend` file (for example `--frames 1..120`).")
        shots = [
            ShotSpec(
                shot_id=Path(args.blend).stem,
                blend_path=Path(args.blend).resolve(),
                frames=parse_frames_spec(args.frames),
            )
        ]

    gpu_spec = args.gpu if args.gpu is not None else defaults.gpu
    retry_seconds = args.retry_seconds if args.retry_seconds is not None else defaults.retry_seconds
    primary_wait = (
        args.primary_wait_minutes if args.primary_wait_minutes is not None else defaults.primary_wait_minutes
    )
    probe_threads = args.probe_threads if args.probe_threads is not None else defaults.probe_threads
    max_hours = args.max_hours if args.max_hours is not None else defaults.max_hours
    workers = args.workers if args.workers is not None else defaults.workers
    blender_version = args.blender_version if args.blender_version is not None else defaults.blender_version
    auth = args.auth if args.auth is not None else defaults.auth

    if retry_seconds < MIN_RETRY_SECONDS:
        raise ValueError(f"--retry-seconds must be at least {MIN_RETRY_SECONDS:g}")
    if not (1 <= probe_threads <= MAX_SAFE_PROBE_THREADS):
        raise ValueError(f"--probe-threads must be between 1 and {MAX_SAFE_PROBE_THREADS}")

    gpus = parse_gpu_list(gpu_spec)
    cfg = RenderConfig(
        shots=shots,
        out_dir=Path(args.out).resolve(),
        gpus=gpus,
        workers=workers,
        chunk_size=args.chunk,
        sub_workers=args.sub_workers,
        prefix=args.prefix,
        blender_version=blender_version,
        blender_url=args.blender_url,
        samples=args.samples,
        adaptive_threshold=args.noise,
        min_samples=args.min_samples,
        res_x=args.res_x,
        res_y=args.res_y,
        res_percent=args.res_percent,
        image_format=args.format,
        jpeg_quality=args.jpeg_quality,
        denoiser=args.denoiser,
        denoise_prefilter=args.denoise_prefilter,
        allow_cpu=args.allow_cpu,
        allow_blank=args.allow_blank,
        high_mem=args.high_mem,
        acquire_hours=args.acquire_hours,
        retry_seconds=retry_seconds,
        primary_wait_minutes=primary_wait,
        probe_threads=probe_threads,
        max_hours=max_hours,
        chunk_timeout_s=int(args.chunk_timeout_hours * 3600),
        poll_s=args.poll_seconds,
        max_retries=args.max_retries,
        keep_sessions=args.keep,
        auth=auth,
        state_dir=args.state_dir,
    )
    summary = run_render(cfg)
    return 0 if summary["missing_frames"] == 0 else 1


def _cmd_exec(args: argparse.Namespace) -> int:
    defaults = load_defaults(state_dir=args.state_dir)
    gpu_spec = args.gpu if args.gpu is not None else defaults.gpu
    retry_seconds = args.retry_seconds if args.retry_seconds is not None else defaults.retry_seconds
    primary_wait = (
        args.primary_wait_minutes if args.primary_wait_minutes is not None else defaults.primary_wait_minutes
    )
    probe_threads = args.probe_threads if args.probe_threads is not None else defaults.probe_threads
    max_hours = args.max_hours if args.max_hours is not None else defaults.max_hours
    blender_version = args.blender_version if args.blender_version is not None else defaults.blender_version
    auth = args.auth if args.auth is not None else defaults.auth

    if retry_seconds < MIN_RETRY_SECONDS:
        raise ValueError(f"--retry-seconds must be at least {MIN_RETRY_SECONDS:g}")
    if not (1 <= probe_threads <= MAX_SAFE_PROBE_THREADS):
        raise ValueError(f"--probe-threads must be between 1 and {MAX_SAFE_PROBE_THREADS}")

    gpus = parse_gpu_list(gpu_spec)
    env: dict[str, str] = {}
    for pair in args.env:
        if "=" not in pair:
            raise ValueError(f"--env expects KEY=VALUE (got {pair!r})")
        k, v = pair.split("=", 1)
        env[k] = v

    extras: list[tuple[Path, str]] = []
    for pair in args.extra:
        if "=" not in pair:
            raise ValueError(f"--extra expects LOCAL_PATH=REMOTE_REL_PATH (got {pair!r})")
        local_p, rel_p = pair.rsplit("=", 1)
        extras.append((Path(local_p), rel_p))

    cfg = ExecConfig(
        project_root=Path(args.project_root).resolve(),
        runs=list(args.run),
        inputs=list(args.input),
        extras=extras,
        extensions=[Path(p) for p in args.extension],
        blend_rel=args.blend,
        env=env,
        gpus=gpus,
        out_dir=Path(args.out).resolve(),
        session_name=args.session,
        blender_version=blender_version,
        blender_url=args.blender_url,
        high_mem=args.high_mem,
        acquire_hours=args.acquire_hours,
        retry_seconds=retry_seconds,
        primary_wait_minutes=primary_wait,
        probe_threads=probe_threads,
        max_hours=max_hours,
        poll_s=args.poll_seconds,
        keep_session=args.keep,
        apply_outputs=not args.no_apply,
        auth=auth,
        state_dir=args.state_dir,
    )
    result = run_exec(cfg)
    return int(result["exit_code"])


def _cmd_stop(args: argparse.Namespace) -> int:
    colab_exe = find_colab_binary()
    state_dir = args.state_dir or DEFAULT_STATE_DIR
    defaults = load_defaults(state_dir=state_dir)
    auth = args.auth if args.auth is not None else defaults.auth
    targets: list[tuple[str, Path | None]] = []

    if args.all:
        seen: set[str] = set()
        for g in list_guards(state_dir=state_dir):
            name = g["session"]
            seen.add(name)
            cfg_p = Path(g["config_path"]) if g.get("config_path") else None
            targets.append((name, cfg_p))
        if state_dir.exists():
            for cfg_file in sorted(state_dir.glob("sessions-*.json")):
                name = cfg_file.stem[len("sessions-") :]
                if name not in seen:
                    seen.add(name)
                    targets.append((name, cfg_file))
    else:
        for name in args.sessions:
            targets.append((name, None))

    if not targets:
        print("No sessions specified or tracked. Pass session names or `--all`.")
        return 0

    exit_code = 0
    for name, cfg_path in targets:
        sess = ColabSession(
            name,
            colab_exe=colab_exe,
            auth=auth,
            state_dir=state_dir,
            config_path=cfg_path,
        )
        rc = sess.stop(cancel_guard=True, log_fn=print)
        stop_guard(name, state_dir=state_dir)
        if rc != 0:
            exit_code = 1
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colab-blender",
        description="Offload headless Blender Cycles renders and Python jobs to Google Colab GPU VMs.",
    )
    parser.add_argument("--version", action="version", version=f"colab-blender {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # configure
    p_cfg = sub.add_parser(
        "configure",
        help="Configure saved GPU, retry interval, probe threads, and watchdog defaults (interactive or via flags).",
    )
    p_cfg.add_argument("--show", action="store_true", help="Print saved defaults and GPU specs/cost table.")
    p_cfg.add_argument("--reset", action="store_true", help="Delete saved defaults and restore built-in values.")
    p_cfg.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt only for options not already supplied via flags.",
    )
    p_cfg.add_argument("--gpu", default=None, help="Default GPU preference order, e.g. `G4,L4` or `L4,T4` or `CPU`.")
    p_cfg.add_argument("--retry-seconds", type=float, default=None, help="Seconds between retry rounds on 503 (for example 30, 45, 60).")
    p_cfg.add_argument(
        "--probe-threads",
        type=int,
        default=None,
        help=f"Safe concurrent acquisition probes per worker (1..{MAX_SAFE_PROBE_THREADS}).",
    )
    p_cfg.add_argument(
        "--primary-wait-minutes",
        type=float,
        default=None,
        help="Minutes to poll only the first GPU before falling back to later GPUs.",
    )
    p_cfg.add_argument("--max-hours", type=float, default=None, help="Default local safety watchdog limit in hours.")
    p_cfg.add_argument("--workers", type=int, default=None, help="Default parallel Colab VMs for `render`.")
    p_cfg.add_argument("--blender-version", default=None, help=f"Default Blender version (built-in: {DEFAULT_BLENDER_VERSION}).")
    _add_common_colab_args(p_cfg)
    p_cfg.set_defaults(func=_cmd_configure)

    # doctor
    p_doc = sub.add_parser("doctor", help="Verify google-colab-cli installation, authentication, and balance.")
    _add_common_colab_args(p_doc)
    p_doc.set_defaults(func=_cmd_doctor)

    # pack
    p_pack = sub.add_parser("pack", help="Pack external assets into a compressed `.blend` locally before renting a GPU.")
    p_pack.add_argument("input_blend", type=Path, help="Source `.blend` file (never modified).")
    p_pack.add_argument("output_blend", type=Path, help="Destination packed `.blend` file.")
    p_pack.add_argument("--blender", default=None, help="Path to local Blender executable.")
    p_pack.set_defaults(func=_cmd_pack)

    # render
    p_ren = sub.add_parser("render", help="Render frames of a `.blend` or multi-shot manifest across 1..N Colab GPUs.")
    p_ren.add_argument("blend", nargs="?", default=None, help="Packed `.blend` file to render.")
    p_ren.add_argument("--manifest", default=None, help="Multi-shot JSON manifest path.")
    p_ren.add_argument("--frames", default=None, help="Frames to render, e.g. `1..120`, `1..144:2`, or `1,10,25`.")
    p_ren.add_argument("--out", required=True, help="Local output directory for rendered frames.")
    p_ren.add_argument("--gpu", default=None, help="Comma-separated GPU preference order (or `CPU`). Uses saved default if omitted.")
    p_ren.add_argument("--workers", type=int, default=None, help="Parallel Colab VM sessions to allocate (default from config or 1).")
    p_ren.add_argument("--chunk", type=int, default=8, help="Frames per work-queue chunk (default: 8).")
    p_ren.add_argument("--sub-workers", type=int, default=1, help="Parallel Blender processes per GPU VM (default: 1).")
    p_ren.add_argument("--prefix", default="cb-render", help="Session name prefix (default: `cb-render`).")
    p_ren.add_argument("--blender-version", default=None, help=f"Blender version to install on VMs (default from config or {DEFAULT_BLENDER_VERSION}).")
    p_ren.add_argument("--blender-url", default=None, help="Optional custom Blender Linux x64 `.tar.xz` URL.")
    p_ren.add_argument("--samples", type=int, default=None, help="Override Cycles max samples.")
    p_ren.add_argument("--noise", type=float, default=None, help="Override Cycles adaptive noise threshold.")
    p_ren.add_argument("--min-samples", type=int, default=None, help="Override Cycles adaptive min samples.")
    p_ren.add_argument("--res-x", type=int, default=None, help="Override render width in pixels.")
    p_ren.add_argument("--res-y", type=int, default=None, help="Override render height in pixels.")
    p_ren.add_argument("--res-percent", type=int, default=100, help="Render resolution percentage (default: 100).")
    p_ren.add_argument("--format", default="PNG", choices=("PNG", "JPEG", "OPEN_EXR"), help="Output frame format (default: PNG).")
    p_ren.add_argument("--jpeg-quality", type=int, default=95, help="JPEG quality 1-100 (default: 95).")
    p_ren.add_argument(
        "--denoiser",
        default="OPENIMAGEDENOISE",
        choices=("OPENIMAGEDENOISE", "OPTIX", "NONE"),
        help="Cycles denoiser. OPENIMAGEDENOISE uses GPU OIDN on Colab (default: OPENIMAGEDENOISE).",
    )
    p_ren.add_argument("--denoise-prefilter", default="ACCURATE", choices=("FAST", "ACCURATE", "NONE"), help="OIDN prefilter mode.")
    p_ren.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback if Cycles sees no GPU.")
    p_ren.add_argument("--allow-blank", action="store_true", help="Allow all-black frames during output verification.")
    p_ren.add_argument("--high-mem", action="store_true", help="Request high-RAM Colab shape where supported.")
    p_ren.add_argument("--acquire-hours", type=float, default=2.0, help="Max hours to wait for GPU availability.")
    p_ren.add_argument("--retry-seconds", type=float, default=None, help="Seconds between retry rounds on 503 (min 10; default from config or 30).")
    p_ren.add_argument("--primary-wait-minutes", type=float, default=None, help="Minutes to hold out for the first GPU before falling back.")
    p_ren.add_argument(
        "--probe-threads",
        type=int,
        default=None,
        help=f"Safe concurrent acquisition probes per worker (1..{MAX_SAFE_PROBE_THREADS}; extra winners stop immediately).",
    )
    p_ren.add_argument("--max-hours", type=float, default=None, help="Hard safety limit per session before detached guard stops it.")
    p_ren.add_argument("--chunk-timeout-hours", type=float, default=4.0, help="Max hours per single chunk.")
    p_ren.add_argument("--poll-seconds", type=float, default=30.0, help="Seconds between remote status polls.")
    p_ren.add_argument("--max-retries", type=int, default=3, help="Max attempts per chunk on render failure.")
    p_ren.add_argument("--keep", action="store_true", help="Keep VMs running on exit (safety guard still applies).")
    _add_common_colab_args(p_ren)
    p_ren.set_defaults(func=_cmd_render)

    # exec
    p_ex = sub.add_parser("exec", help="Run headless Blender Python scripts on a Colab VM and download changed files.")
    p_ex.add_argument("--project-root", default=".", help="Local project root preserved on the VM (default: current directory).")
    p_ex.add_argument("--run", action="append", required=True, help="Blender script (relative to project root) plus optional args. Repeatable.")
    p_ex.add_argument("--input", action="append", default=[], help="File or directory relative to project root to upload. Repeatable.")
    p_ex.add_argument("--extra", action="append", default=[], help="Upload outside file as `LOCAL_PATH=REMOTE_REL_PATH`. Repeatable.")
    p_ex.add_argument("--extension", action="append", default=[], help="Local Blender extension folder to install on the VM. Repeatable.")
    p_ex.add_argument("--blend", default=None, help="Optional `.blend` (relative to project root) opened before each script.")
    p_ex.add_argument("--env", action="append", default=[], help="Environment variable `KEY=VALUE` for remote Blender runs. Repeatable.")
    p_ex.add_argument("--out", default="./colab_out", help="Local directory for downloaded logs and outputs.")
    p_ex.add_argument("--session", default="cb-exec", help="Colab session name (default: `cb-exec`).")
    p_ex.add_argument("--gpu", default=None, help="Comma-separated GPU preference order (or `CPU`). Uses saved default if omitted.")
    p_ex.add_argument("--blender-version", default=None, help=f"Blender version to install on VM (default from config or {DEFAULT_BLENDER_VERSION}).")
    p_ex.add_argument("--blender-url", default=None, help="Optional custom Blender Linux x64 `.tar.xz` URL.")
    p_ex.add_argument("--high-mem", action="store_true", help="Request high-RAM Colab shape where supported.")
    p_ex.add_argument("--acquire-hours", type=float, default=1.0, help="Max hours to wait for VM availability.")
    p_ex.add_argument("--retry-seconds", type=float, default=None, help="Seconds between retry rounds on 503 (min 10; default from config or 30).")
    p_ex.add_argument("--primary-wait-minutes", type=float, default=None, help="Minutes to hold out for the first GPU before falling back.")
    p_ex.add_argument(
        "--probe-threads",
        type=int,
        default=None,
        help=f"Safe concurrent acquisition probes (1..{MAX_SAFE_PROBE_THREADS}; extra winners stop immediately).",
    )
    p_ex.add_argument("--max-hours", type=float, default=None, help="Hard safety limit before detached guard stops the VM.")
    p_ex.add_argument("--poll-seconds", type=float, default=15.0, help="Seconds between remote status polls.")
    p_ex.add_argument("--keep", action="store_true", help="Keep VM running on exit (safety guard still applies).")
    p_ex.add_argument("--no-apply", action="store_true", help="Save downloaded outputs under `--out` without copying them into `--project-root`.")
    _add_common_colab_args(p_ex)
    p_ex.set_defaults(func=_cmd_exec)

    # stop
    p_stop = sub.add_parser("stop", help="Stop Colab sessions and cancel their local safety guards.")
    p_stop.add_argument("sessions", nargs="*", help="Session names to stop.")
    p_stop.add_argument("--all", action="store_true", help="Stop every session tracked in colab-blender state.")
    _add_common_colab_args(p_stop)
    p_stop.set_defaults(func=_cmd_stop)

    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, ColabAuthError, ColabError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
