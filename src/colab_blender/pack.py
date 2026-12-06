"""Pack external textures, fonts, and linked data into a `.blend` file locally.

Run this step before renting a billable Colab GPU so the remote Linux VM receives
a self-contained `.blend` with no broken local Windows/macOS file paths.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from pathlib import Path

from .colab_client import sha256_file
from .guard import NO_WINDOW

_PACK_PY_EXPR = (
    "import bpy, sys\n"
    "args = sys.argv[sys.argv.index('--') + 1:]\n"
    "src, dst = args[0], args[1]\n"
    "bpy.ops.wm.open_mainfile(filepath=src)\n"
    "try:\n"
    "    bpy.ops.file.pack_all()\n"
    "except Exception as exc:\n"
    "    print(f'pack_all warning: {exc}', flush=True)\n"
    "bpy.context.scene.render.use_persistent_data = True\n"
    "bpy.ops.wm.save_as_mainfile(filepath=dst, compress=True)\n"
    "print(f'PACKED_OK {dst}', flush=True)\n"
)


def find_local_blender(override: str | None = None) -> str | None:
    """Find a local Blender executable for optional pre-upload packing."""
    candidates: list[str] = []
    if override:
        candidates.append(override)
    env_exe = os.environ.get("BLENDER_EXE", "").strip()
    if env_exe:
        candidates.append(env_exe)
    on_path = shutil.which("blender")
    if on_path:
        candidates.append(on_path)

    if os.name == "nt":
        for pattern in (
            r"C:\Program Files\Blender Foundation\Blender *\blender.exe",
            r"C:\Program Files (x86)\Blender Foundation\Blender *\blender.exe",
        ):
            candidates.extend(sorted(glob.glob(pattern), reverse=True))
    else:
        candidates.extend(
            [
                "/Applications/Blender.app/Contents/MacOS/Blender",
                "/usr/bin/blender",
                "/usr/local/bin/blender",
            ]
        )

    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return None


def pack_blend(
    source_blend: str | Path,
    output_blend: str | Path,
    *,
    blender_exe: str | None = None,
) -> Path:
    """Create a compressed, self-contained copy of `source_blend` at `output_blend`.

    Verifies that `source_blend` is unchanged by comparing its SHA-256 before and
    after Blender exits.
    """
    src = Path(source_blend).resolve()
    dst = Path(output_blend).resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    if src == dst:
        raise ValueError("Output path must differ from the source .blend so the source stays untouched.")

    exe = find_local_blender(blender_exe)
    if not exe:
        raise FileNotFoundError(
            "Local Blender executable not found. Pass --blender <path> or set BLENDER_EXE."
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    before_hash = sha256_file(src)

    cmd = [
        exe,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python-expr",
        _PACK_PY_EXPR,
        "--",
        str(src),
        str(dst),
    ]
    kwargs: dict[str, object] = {"capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace"}
    if os.name == "nt":
        kwargs["creationflags"] = NO_WINDOW

    proc = subprocess.run(cmd, **kwargs)  # type: ignore[arg-type]
    if proc.returncode != 0 or not dst.is_file():
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-1000:]
        raise RuntimeError(f"Blender pack failed (rc={proc.returncode}):\n{tail}")

    after_hash = sha256_file(src)
    if before_hash != after_hash:
        raise RuntimeError(f"Source file changed during pack: {src}")

    return dst
