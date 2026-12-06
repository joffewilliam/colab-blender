"""Remote scripts uploaded to and executed on Google Colab Linux VMs.

None of these scripts run on the local machine and none embed local paths or
credentials. Parameters arrive through `CB_*` environment variables or a JSON
spec file written to `/content/`.
"""

from __future__ import annotations

import re

DEFAULT_BLENDER_VERSION = "5.2.0"

APT_HEADLESS_LIBS = (
    "libxi6",
    "libxxf86vm1",
    "libxfixes3",
    "libxrender1",
    "libgl1",
    "libxkbcommon0",
    "libsm6",
    "libegl1",
    "libglu1-mesa",
)

OFFICIAL_MIRROR_BASES = (
    "https://mirrors.ocf.berkeley.edu/blender/release",
    "https://download.blender.org/release",
    "https://ftp.halifax.rwth-aachen.de/blender/release",
    "https://ftp.nluug.nl/pub/graphics/blender/release",
)

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def blender_mirror_urls(
    version: str = DEFAULT_BLENDER_VERSION,
    *,
    worker_index: int = 0,
    custom_url: str | None = None,
) -> list[str]:
    """Build a rotated list of official Blender Linux x64 archive URLs."""
    match = _VERSION_RE.match(version.strip())
    if not match:
        raise ValueError(f"Blender version must look like X.Y.Z (got {version!r})")
    major, minor, _patch = match.groups()
    rel = f"Blender{major}.{minor}/blender-{version}-linux-x64.tar.xz"
    urls = [f"{base}/{rel}" for base in OFFICIAL_MIRROR_BASES]
    shift = worker_index % len(urls)
    rotated = urls[shift:] + urls[:shift]
    if custom_url:
        return [custom_url, *rotated]
    return rotated


def blender_major_minor(version: str = DEFAULT_BLENDER_VERSION) -> str:
    """Return `major.minor` (for example `5.2`) from `major.minor.patch`."""
    match = _VERSION_RE.match(version.strip())
    if not match:
        raise ValueError(f"Blender version must look like X.Y.Z (got {version!r})")
    return f"{match.group(1)}.{match.group(2)}"


# Runs inside the Colab VM Jupyter kernel. Orchestrator uploads this file to
# `/content/cb_remote_worker.py` and invokes its functions via `colab exec`.
REMOTE_RENDER_WORKER_PY = r'''"""Remote Blender Cycles worker running inside a Google Colab VM."""
import glob
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import zipfile

WORK_DIR = "/content/cb_work"
OUT_DIR = "/content/cb_out"
LOGS_DIR = "/content/cb_logs"
BLENDER_ROOT = "/content/cb_blender"
CYCLES_RUNNER_PATH = "/content/cb_cycles_runner.py"

APT_LIBS = [
    "libxi6", "libxxf86vm1", "libxfixes3", "libxrender1",
    "libgl1", "libxkbcommon0", "libsm6", "libegl1", "libglu1-mesa",
]
FRAME_RE = re.compile(r"^frame_(\d{4,6})\.(png|jpg|jpeg|exr)$", re.IGNORECASE)

try:
    PROCS  # noqa: F821
except NameError:
    PROCS = {}


CYCLES_RUNNER_PY = r"""
import json
import os
import sys
import time
import bpy

argv = sys.argv
args = argv[argv.index("--") + 1:]
cfg = json.loads(args[0])

blend_path = cfg.get("blend_path")
if blend_path:
    bpy.ops.wm.open_mainfile(filepath=blend_path)

try:
    bpy.ops.preferences.addon_enable(module="cycles")
except Exception:
    pass

scene = bpy.context.scene
scene.render.engine = "CYCLES"

require_gpu = bool(cfg.get("require_gpu", True))
backend_used = "CPU"
prefs = bpy.context.preferences.addons["cycles"].preferences
for backend in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = backend
        if hasattr(prefs, "refresh_devices"):
            prefs.refresh_devices()
        if hasattr(prefs, "get_devices_for_type"):
            prefs.get_devices_for_type(backend)
        else:
            prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = (d.type == backend)
            scene.cycles.device = "GPU"
            backend_used = f"{backend} ({gpus[0].name})"
            break
    except Exception as exc:
        print(f"CB_BACKEND_SKIP {backend}: {exc}", flush=True)

if backend_used == "CPU":
    if require_gpu:
        raise RuntimeError("No OPTIX or CUDA GPU device detected by Cycles; aborting to avoid billing a GPU VM for CPU rendering.")
    scene.cycles.device = "CPU"

if cfg.get("res_x"):
    scene.render.resolution_x = int(cfg["res_x"])
if cfg.get("res_y"):
    scene.render.resolution_y = int(cfg["res_y"])
scene.render.resolution_percentage = int(cfg.get("res_percent", 100))

if cfg.get("samples") is not None:
    scene.cycles.samples = int(cfg["samples"])
if cfg.get("adaptive_threshold") is not None:
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = float(cfg["adaptive_threshold"])
if cfg.get("min_samples") is not None and hasattr(scene.cycles, "adaptive_min_samples"):
    scene.cycles.adaptive_min_samples = int(cfg["min_samples"])

denoiser = str(cfg.get("denoiser", "OPENIMAGEDENOISE")).upper()
if denoiser == "NONE":
    scene.cycles.use_denoising = False
else:
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = denoiser
        if denoiser == "OPENIMAGEDENOISE":
            # Colab VMs generally lack nvoptix.bin for OPTIX denoising and have few vCPUs,
            # so GPU-accelerated OpenImageDenoise avoids ~40s/frame CPU stalls.
            if hasattr(scene.cycles, "denoising_input_passes"):
                scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
            if hasattr(scene.cycles, "denoising_use_gpu"):
                scene.cycles.denoising_use_gpu = True
            if hasattr(scene.cycles, "denoising_prefilter") and cfg.get("denoise_prefilter"):
                scene.cycles.denoising_prefilter = str(cfg["denoise_prefilter"])
    except Exception as exc:
        print(f"CB_DENOISER_NOTE {exc}", flush=True)

scene.render.use_persistent_data = True
img_fmt = str(cfg.get("image_format", "PNG")).upper()
if hasattr(scene.render.image_settings, "media_type"):
    scene.render.image_settings.media_type = "IMAGE"
scene.render.image_settings.file_format = img_fmt
if img_fmt == "JPEG":
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.quality = int(cfg.get("jpeg_quality", 95))
elif img_fmt == "PNG":
    scene.render.image_settings.color_mode = cfg.get("color_mode", "RGB")
    scene.render.image_settings.compression = 15

out_dir = cfg["out_dir"]
os.makedirs(out_dir, exist_ok=True)
scene.render.use_file_extension = True
scene.render.use_overwrite = True

frames = [int(f) for f in cfg["frames"]]
print(
    f"CB_RENDER_START backend={backend_used} denoiser={denoiser} "
    f"gpu_denoise={getattr(scene.cycles, 'denoising_use_gpu', False)} "
    f"samples={scene.cycles.samples} res={scene.render.resolution_x}x{scene.render.resolution_y} "
    f"frames={len(frames)} ({frames[0]}..{frames[-1]})",
    flush=True,
)

t0 = time.time()
for fr in frames:
    scene.frame_set(fr)
    scene.render.filepath = os.path.join(out_dir, f"frame_{fr:04d}")
    bpy.ops.render.render(write_still=True)
    print(f"CB_FRAME_SAVED {fr}", flush=True)

dt = time.time() - t0
print(f"CB_RENDER_DONE count={len(frames)} seconds={dt:.1f} spf={dt / max(1, len(frames)):.2f}", flush=True)
"""


def find_blender(version):
    base = os.path.join(BLENDER_ROOT, version)
    if not os.path.isdir(base):
        return None
    for root, _dirs, files in os.walk(base):
        if "blender" in files and os.access(os.path.join(root, "blender"), os.X_OK):
            return os.path.join(root, "blender")
    return None


def setup():
    t0 = time.time()
    version = os.environ["CB_BLENDER_VERSION"]
    urls = json.loads(os.environ["CB_BLENDER_URLS"])
    require_gpu = os.environ.get("CB_REQUIRE_GPU", "1") == "1"
    bundle_zip = os.environ.get("CB_BUNDLE_ZIP", "")

    # Stop any leftover Blender process from an earlier run on a reused VM.
    subprocess.run(["pkill", "-f", BLENDER_ROOT + "/"], check=False)
    PROCS.clear()
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    if bundle_zip and os.path.exists(bundle_zip):
        with zipfile.ZipFile(bundle_zip) as zf:
            zf.extractall(WORK_DIR)
        print("setup: bundle extracted", flush=True)

    # Install headless X11/OpenGL shared libraries required by Blender Linux builds.
    subprocess.run(["apt-get", "-qq", "update"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(
        ["apt-get", "-y", "-qq", "install", *APT_LIBS],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    exe = find_blender(version)
    if not exe:
        tar_path = f"/content/blender-{version}.tar.xz"
        for url in urls:
            print(f"setup: downloading {url}", flush=True)
            r = subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "-A", "Mozilla/5.0", "-o", tar_path, url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if r.returncode == 0 and os.path.exists(tar_path) and os.path.getsize(tar_path) > 100_000_000:
                break
        else:
            print("CB_SETUP_FAIL Blender download failed from all mirrors", flush=True)
            return
        dest = os.path.join(BLENDER_ROOT, version)
        os.makedirs(dest, exist_ok=True)
        subprocess.run(["tar", "-xf", tar_path, "-C", dest], check=True)
        os.remove(tar_path)
        exe = find_blender(version)

    if not exe:
        print("CB_SETUP_FAIL Blender binary not found after extraction", flush=True)
        return

    with open(CYCLES_RUNNER_PATH, "w", encoding="utf-8") as fh:
        fh.write(CYCLES_RUNNER_PY)

    ver_lines = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout.splitlines()
    ver = ver_lines[0] if ver_lines else version
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    probe = subprocess.run(
        [
            exe, "-b", "--factory-startup", "--python-expr",
            "import bpy\n"
            "p = bpy.context.preferences.addons['cycles'].preferences\n"
            "for t in ('OPTIX', 'CUDA'):\n"
            "    try:\n"
            "        p.compute_device_type = t; p.get_devices()\n"
            "        print('DEVICES', t, [d.name for d in p.devices if d.type == t])\n"
            "    except Exception as e:\n"
            "        print('DEVICES', t, 'error', e)\n",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    devices = [ln for ln in probe.stdout.splitlines() if ln.startswith("DEVICES")]
    has_gpu = any("[" in d and "[]" not in d and "error" not in d for d in devices)
    if require_gpu and not has_gpu:
        print("CB_SETUP_FAIL " + json.dumps({"blender": ver, "gpu": gpu, "devices": devices}), flush=True)
        return

    print(
        "CB_SETUP_OK "
        + json.dumps({"blender": ver, "gpu": gpu, "devices": devices, "seconds": round(time.time() - t0, 1)}),
        flush=True,
    )


def start():
    spec = json.loads(os.environ["CB_JOB_SPEC"])
    job = spec["job"]
    version = spec["blender_version"]
    exe = find_blender(version)
    if not exe:
        print("CB_START_FAIL Blender not installed", flush=True)
        return

    job_out = os.path.join(OUT_DIR, job)
    shutil.rmtree(job_out, ignore_errors=True)
    os.makedirs(job_out, exist_ok=True)

    frames = [int(f) for f in spec["frames"]]
    sub_workers = max(1, min(int(spec.get("sub_workers", 1)), len(frames)))
    chunk_timeout_s = int(spec.get("chunk_timeout_s", 14400))

    # Split frames across parallel sub-workers on this GPU.
    buckets = [[] for _ in range(sub_workers)]
    for idx, fr in enumerate(frames):
        buckets[idx % sub_workers].append(fr)

    procs = []
    log_paths = []
    for sub_idx, bucket in enumerate(buckets):
        if not bucket:
            continue
        sub_cfg = dict(spec)
        sub_cfg["frames"] = bucket
        sub_cfg["out_dir"] = job_out
        if spec.get("script_path"):
            cmd = [
                "timeout", str(chunk_timeout_s),
                exe, "-b", "--factory-startup", "--python-exit-code", "1",
                "--python", spec["script_path"], "--",
                *spec.get("script_args", []),
                "--frames", ",".join(str(f) for f in bucket),
                "--out", job_out,
            ]
        else:
            cmd = [
                "timeout", str(chunk_timeout_s),
                exe, "-b", "--factory-startup", "--python-exit-code", "1",
                "--python", CYCLES_RUNNER_PATH, "--", json.dumps(sub_cfg),
            ]
        env = os.environ.copy()
        for k, v in (spec.get("extra_env") or {}).items():
            env[str(k)] = str(v)
        log_path = os.path.join(LOGS_DIR, f"{job}_w{sub_idx + 1}.log")
        log_paths.append(log_path)
        log_fh = open(log_path, "w", encoding="utf-8")
        p = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env, cwd=WORK_DIR, start_new_session=True)
        procs.append(p)

    PROCS[job] = {"procs": procs, "logs": log_paths}
    print("CB_STARTED " + json.dumps({"job": job, "pids": [p.pid for p in procs]}), flush=True)


def status():
    job = os.environ["CB_JOB"]
    job_out = os.path.join(OUT_DIR, job)
    entry = PROCS.get(job)
    frames = []
    if os.path.isdir(job_out):
        for fn in os.listdir(job_out):
            m = FRAME_RE.match(fn)
            if m:
                frames.append(int(m.group(1)))
    frames.sort()

    if entry is None:
        print("CB_STATUS " + json.dumps({"job": job, "known": False, "running": False, "rc": None, "frames": frames, "tail": []}), flush=True)
        return

    rcs = [p.poll() for p in entry["procs"]]
    running = any(rc is None for rc in rcs)
    combined_rc = None if running else (0 if all(rc == 0 for rc in rcs) else next(rc for rc in rcs if rc != 0))
    tail = []
    for lp in entry["logs"]:
        if os.path.exists(lp):
            with open(lp, errors="replace") as fh:
                lines = fh.read().splitlines()
            tail.extend(
                [ln for ln in lines if any(k in ln for k in ("CB_", "Error", "Traceback", "Saved:"))][-3:]
            )
    print(
        "CB_STATUS "
        + json.dumps({"job": job, "known": True, "running": running, "rc": combined_rc, "frames": frames, "tail": tail[-4:]}),
        flush=True,
    )


def pack():
    job = os.environ["CB_JOB"]
    job_out = os.path.join(OUT_DIR, job)
    tar_path = f"/content/cb_pack_{job}.tar"
    names = sorted(f for f in os.listdir(job_out) if FRAME_RE.match(f)) if os.path.isdir(job_out) else []
    with tarfile.open(tar_path, "w") as tf:
        for fn in names:
            tf.add(os.path.join(job_out, fn), arcname=fn)
    print("CB_PACKED " + json.dumps({"job": job, "tar": tar_path, "count": len(names), "bytes": os.path.getsize(tar_path)}), flush=True)


def pack_all():
    tar_path = "/content/cb_pack_all.tar"
    count = 0
    seen = set()
    with tarfile.open(tar_path, "w") as tf:
        for job_dir in sorted(glob.glob(os.path.join(OUT_DIR, "*"))):
            if not os.path.isdir(job_dir):
                continue
            for fn in sorted(os.listdir(job_dir)):
                if FRAME_RE.match(fn) and fn not in seen:
                    tf.add(os.path.join(job_dir, fn), arcname=fn)
                    seen.add(fn)
                    count += 1
    print("CB_PACKED " + json.dumps({"job": "all", "tar": tar_path, "count": count, "bytes": os.path.getsize(tar_path)}), flush=True)


def cleanup():
    job = os.environ["CB_JOB"]
    shutil.rmtree(os.path.join(OUT_DIR, job), ignore_errors=True)
    tar_path = f"/content/cb_pack_{job}.tar"
    if os.path.exists(tar_path):
        os.remove(tar_path)
    print("CB_CLEANED " + job, flush=True)


def log_tail():
    job = os.environ["CB_JOB"]
    entry = PROCS.get(job)
    paths = entry["logs"] if entry else sorted(glob.glob(os.path.join(LOGS_DIR, f"{job}_*.log")))
    lines = []
    for lp in paths:
        if os.path.exists(lp):
            with open(lp, errors="replace") as fh:
                lines.append(f"--- {os.path.basename(lp)} ---")
                lines.extend(fh.read().splitlines()[-40:])
    print("CB_LOG " + json.dumps(lines[-80:]), flush=True)
'''


REMOTE_SCRIPT_RUNNER_SH = r"""#!/usr/bin/env bash
# Runs a chain of headless Blender Python scripts inside /content/cb_project.
# Writes logs and every newly created or modified file into /content/cb_out.tgz,
# then writes /content/cb_out/final last so the host knows packaging completed.
set -u
PROJECT=/content/cb_project
OUT=/content/cb_out
mkdir -p "$OUT/logs"
echo running > "$OUT/status"
touch "$OUT/start_marker"
sleep 1

BLENDER=$(cat /content/cb_blender_path)
MAX_SECONDS=${CB_MAX_SECONDS:-10800}
THREADS=$(nproc)
N=0

cd "$PROJECT" || { echo failed > "$OUT/status"; echo failed > "$OUT/final"; exit 1; }

while IFS= read -r line || [ -n "$line" ]; do
  [ -z "$line" ] && continue
  N=$((N + 1))
  script=${line%% *}
  args=""
  [ "$script" != "$line" ] && args=${line#* }
  echo "$N $line" > "$OUT/current"
  base=$(basename "$script" .py)
  log="$OUT/logs/${N}-${base}.log"
  echo "RUN $N $line" >> "$OUT/runs.log"
  start_ts=$(date +%s)
  # shellcheck disable=SC2086
  if [ -n "${CB_BLEND_FILE:-}" ]; then
    timeout "$MAX_SECONDS" "$BLENDER" -b --factory-startup -t "$THREADS" "$CB_BLEND_FILE" --python-exit-code 1 --python "$script" -- $args > "$log" 2>&1
  else
    timeout "$MAX_SECONDS" "$BLENDER" -b --factory-startup -t "$THREADS" --python-exit-code 1 --python "$script" -- $args > "$log" 2>&1
  fi
  rc=$?
  echo "END $N rc=$rc seconds=$(( $(date +%s) - start_ts ))" >> "$OUT/runs.log"
  if [ "$rc" -ne 0 ]; then
    echo failed > "$OUT/status"
    break
  fi
done < /content/cb_runs.txt

cd "$PROJECT"
find . -type f -newer "$OUT/start_marker" ! -name '*.pyc' ! -path './__pycache__/*' > "$OUT/changed.txt"
tar -czf /content/cb_out_files.tgz -T "$OUT/changed.txt" 2>/dev/null || tar -czf /content/cb_out_files.tgz --files-from /dev/null
[ "$(cat "$OUT/status")" = "running" ] && echo done > "$OUT/status"
tar -czf /content/cb_out.tgz -C /content cb_out cb_out_files.tgz 2>/dev/null
cat "$OUT/status" > "$OUT/final"
"""
