"""Command-line interface for `colab-blender`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .colab_client import ColabAuthError, ColabError, ColabSession, find_colab_binary, parse_gpu_list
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
        help=f"Directory for isolated per-worker session configs and guard PIDs (default: {DEFAULT_STATE_DIR}).",
    )


def _cmd_doctor(args: argparse.Namespace) -> int:
    return run_doctor(auth=args.auth, state_dir=args.state_dir)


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

    gpus = parse_gpu_list(args.gpu)
    cfg = RenderConfig(
        shots=shots,
        out_dir=Path(args.out).resolve(),
        gpus=gpus,
        workers=args.workers,
        chunk_size=args.chunk,
        sub_workers=args.sub_workers,
        prefix=args.prefix,
        blender_version=args.blender_version,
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
        max_hours=args.max_hours,
        chunk_timeout_s=int(args.chunk_timeout_hours * 3600),
        poll_s=args.poll_seconds,
        max_retries=args.max_retries,
        keep_sessions=args.keep,
        auth=args.auth,
        state_dir=args.state_dir,
    )
    summary = run_render(cfg)
    return 0 if summary["missing_frames"] == 0 else 1


def _cmd_exec(args: argparse.Namespace) -> int:
    gpus = parse_gpu_list(args.gpu)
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
        blender_version=args.blender_version,
        blender_url=args.blender_url,
        high_mem=args.high_mem,
        acquire_hours=args.acquire_hours,
        max_hours=args.max_hours,
        poll_s=args.poll_seconds,
        keep_session=args.keep,
        apply_outputs=not args.no_apply,
        auth=args.auth,
        state_dir=args.state_dir,
    )
    result = run_exec(cfg)
    return int(result["exit_code"])


def _cmd_stop(args: argparse.Namespace) -> int:
    colab_exe = find_colab_binary()
    state_dir = args.state_dir or DEFAULT_STATE_DIR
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
            auth=args.auth,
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
    p_ren.add_argument("--gpu", default="G4,L4,T4", help="Comma-separated GPU preference order (or `CPU`).")
    p_ren.add_argument("--workers", type=int, default=1, help="Parallel Colab VM sessions to allocate (default: 1).")
    p_ren.add_argument("--chunk", type=int, default=8, help="Frames per work-queue chunk (default: 8).")
    p_ren.add_argument("--sub-workers", type=int, default=1, help="Parallel Blender processes per GPU VM (default: 1).")
    p_ren.add_argument("--prefix", default="cb-render", help="Session name prefix (default: `cb-render`).")
    p_ren.add_argument("--blender-version", default=DEFAULT_BLENDER_VERSION, help=f"Blender version to install on VMs (default: {DEFAULT_BLENDER_VERSION}).")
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
    p_ren.add_argument("--max-hours", type=float, default=4.0, help="Hard safety limit per session before detached guard stops it.")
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
    p_ex.add_argument("--gpu", default="L4,G4,T4", help="Comma-separated GPU preference order (or `CPU`).")
    p_ex.add_argument("--blender-version", default=DEFAULT_BLENDER_VERSION, help=f"Blender version to install on VM (default: {DEFAULT_BLENDER_VERSION}).")
    p_ex.add_argument("--blender-url", default=None, help="Optional custom Blender Linux x64 `.tar.xz` URL.")
    p_ex.add_argument("--high-mem", action="store_true", help="Request high-RAM Colab shape where supported.")
    p_ex.add_argument("--acquire-hours", type=float, default=1.0, help="Max hours to wait for VM availability.")
    p_ex.add_argument("--max-hours", type=float, default=3.0, help="Hard safety limit before detached guard stops the VM.")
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
