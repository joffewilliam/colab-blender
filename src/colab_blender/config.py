"""Hardware specs, approximate compute-unit costs, and saved user defaults.

Stores only non-secret user preferences (GPU order, retry timing, safe probe count,
and watchdog hours) in `~/.config/colab-cli/colab-blender/defaults.json`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .guard import DEFAULT_STATE_DIR
from .remote_scripts import DEFAULT_BLENDER_VERSION

MAX_SAFE_PROBE_THREADS = 3
MIN_RETRY_SECONDS = 10.0
RETRY_PRESETS = (30, 45, 60)
PRIMARY_WAIT_PRESETS = (0, 5, 15)
MAX_HOURS_PRESETS = (2, 4, 6)


@dataclass(frozen=True)
class GpuSpec:
    """Reference specs and approximate Google Colab burn rate for one accelerator."""

    code: str
    name: str
    vram: str
    architecture: str
    cycles_backend: str
    cu_per_hour: str
    usd_per_hour: str
    notes: str


# Approximate Google Colab compute-unit (CU) rates assuming 100 CU ≈ $9.99 USD.
# Google adjusts rates dynamically by demand and RAM shape; run `colab usage`
# while a session is active to read your exact live burn rate.
GPU_CATALOG: dict[str, GpuSpec] = {
    "G4": GpuSpec(
        code="G4",
        name="NVIDIA RTX PRO 6000 Blackwell",
        vram="96 GB",
        architecture="Blackwell (RT cores)",
        cycles_backend="OptiX",
        cu_per_hour="~8.5-11.0 CU/hr",
        usd_per_hour="~$0.85-$1.10/hr",
        notes="Fastest for Cycles OptiX and heavy scenes; supports --sub-workers 2; scarce capacity.",
    ),
    "L4": GpuSpec(
        code="L4",
        name="NVIDIA L4",
        vram="24 GB",
        architecture="Ada Lovelace (RT cores)",
        cycles_backend="OptiX",
        cu_per_hour="~3.0-4.8 CU/hr",
        usd_per_hour="~$0.30-$0.48/hr",
        notes="Best speed-to-cost ratio and availability for production renders and multi-VM fleets.",
    ),
    "T4": GpuSpec(
        code="T4",
        name="NVIDIA T4",
        vram="15-16 GB",
        architecture="Turing (RT cores)",
        cycles_backend="OptiX / CUDA",
        cu_per_hour="~1.1-1.7 CU/hr",
        usd_per_hour="~$0.11-$0.17/hr",
        notes="Lowest GPU cost and widest availability; good for previews, light scenes, and script builds.",
    ),
    "A100": GpuSpec(
        code="A100",
        name="NVIDIA A100",
        vram="40 GB / 80 GB",
        architecture="Ampere (no RT cores)",
        cycles_backend="CUDA",
        cu_per_hour="~6.8-15.0 CU/hr",
        usd_per_hour="~$0.68-$1.50/hr",
        notes="High VRAM for huge meshes, but slower per dollar than L4/G4 on Cycles raytracing.",
    ),
    "H100": GpuSpec(
        code="H100",
        name="NVIDIA H100",
        vram="80 GB",
        architecture="Hopper (no RT cores)",
        cycles_backend="CUDA",
        cu_per_hour="~15.0-18.0+ CU/hr",
        usd_per_hour="~$1.50-$1.80+/hr",
        notes="Highest burn rate; no hardware RT cores, so rarely cost-effective for Blender Cycles.",
    ),
    "CPU": GpuSpec(
        code="CPU",
        name="High-RAM CPU runtime",
        vram="N/A (8 vCPU)",
        architecture="x86_64 CPU",
        cycles_backend="CPU",
        cu_per_hour="~0.26 CU/hr",
        usd_per_hour="~$0.03/hr",
        notes="Lowest cost for non-Cycles Python geometry builds, rigging, and verification checks.",
    ),
}

GPU_PRESETS: tuple[tuple[str, str], ...] = (
    ("G4", "G4 only — NVIDIA RTX PRO 6000 Blackwell (96 GB, OptiX RT, ~8.5-11.0 CU/hr, ~$0.85-$1.10/hr)"),
    ("A100", "A100 only — NVIDIA A100 (40/80 GB, CUDA / no RT cores, ~6.8-15.0 CU/hr, ~$0.68-$1.50/hr)"),
    ("T4", "T4 only — NVIDIA T4 (15-16 GB, OptiX/CUDA, ~1.1-1.7 CU/hr, ~$0.11-$0.17/hr)"),
    ("L4", "L4 only — NVIDIA L4 (24 GB Ada, OptiX RT, ~3.0-4.8 CU/hr, ~$0.30-$0.48/hr)"),
    ("G4,L4", "G4 -> fallback L4 (96 GB Blackwell -> 24 GB Ada)"),
    ("L4,T4", "L4 -> fallback T4 (24 GB Ada -> 16 GB T4)"),
    ("G4,L4,T4", "G4 -> fallback L4 -> fallback T4"),
    ("A100,L4", "A100 -> fallback L4 (40/80 GB CUDA -> 24 GB Ada)"),
    ("CPU", "CPU only — High-RAM CPU (8 vCPU, ~0.26 CU/hr, ~$0.03/hr; non-Cycles builds and checks)"),
)


@dataclass
class UserDefaults:
    """Saved non-secret defaults for `colab-blender render` and `colab-blender exec`."""

    gpu: str = "G4,L4,T4"
    retry_seconds: float = 30.0
    probe_threads: int = 1
    primary_wait_minutes: float = 0.0
    max_hours: float = 4.0
    workers: int = 1
    blender_version: str = DEFAULT_BLENDER_VERSION
    auth: str | None = None

    def validate(self) -> None:
        from .colab_client import parse_gpu_list

        parse_gpu_list(self.gpu)
        if self.retry_seconds < MIN_RETRY_SECONDS:
            raise ValueError(f"retry_seconds must be at least {MIN_RETRY_SECONDS:g}s (got {self.retry_seconds})")
        if not (1 <= int(self.probe_threads) <= MAX_SAFE_PROBE_THREADS):
            raise ValueError(
                f"probe_threads must be between 1 and {MAX_SAFE_PROBE_THREADS} (got {self.probe_threads})"
            )
        if self.primary_wait_minutes < 0:
            raise ValueError("primary_wait_minutes must be >= 0")
        if self.max_hours <= 0:
            raise ValueError("max_hours must be > 0")
        if self.workers < 1:
            raise ValueError("workers must be >= 1")
        if self.auth not in (None, "oauth2", "adc"):
            raise ValueError(f"auth must be 'oauth2', 'adc', or None (got {self.auth!r})")


def defaults_path(state_dir: Path | None = None) -> Path:
    base = Path(state_dir) if state_dir is not None else DEFAULT_STATE_DIR
    return base / "defaults.json"


def load_defaults(state_dir: Path | None = None) -> UserDefaults:
    """Load saved defaults from disk, falling back to built-in values if missing."""
    path = defaults_path(state_dir)
    if not path.is_file():
        return UserDefaults()
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    defaults = UserDefaults(
        gpu=str(data.get("gpu", UserDefaults.gpu)),
        retry_seconds=float(data.get("retry_seconds", UserDefaults.retry_seconds)),
        probe_threads=int(data.get("probe_threads", UserDefaults.probe_threads)),
        primary_wait_minutes=float(data.get("primary_wait_minutes", UserDefaults.primary_wait_minutes)),
        max_hours=float(data.get("max_hours", UserDefaults.max_hours)),
        workers=int(data.get("workers", UserDefaults.workers)),
        blender_version=str(data.get("blender_version", UserDefaults.blender_version)),
        auth=data.get("auth") or None,
    )
    defaults.validate()
    return defaults


def save_defaults(defaults: UserDefaults, state_dir: Path | None = None) -> Path:
    """Validate and save user defaults to `defaults.json`."""
    defaults.validate()
    path = defaults_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(defaults), indent=2) + "\n", encoding="utf-8")
    return path


def reset_defaults(state_dir: Path | None = None) -> bool:
    """Delete saved defaults file so built-in defaults take effect."""
    path = defaults_path(state_dir)
    if path.exists():
        path.unlink()
        return True
    return False


def format_gpu_table() -> str:
    """Render a plain-text table of supported Colab accelerators and approximate costs."""
    headers = ("GPU", "Hardware", "VRAM", "Cycles", "Approx. CU/hr", "Approx. USD/hr")
    rows = [
        (s.code, s.name, s.vram, s.cycles_backend, s.cu_per_hour, s.usd_per_hour)
        for s in GPU_CATALOG.values()
    ]
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [
        fmt.format(*headers),
        fmt.format(*("-" * w for w in widths)),
        *(fmt.format(*r) for r in rows),
        "",
        "Rates are approximate (assuming 100 compute units = $9.99 USD) and vary dynamically.",
        "Run `colab usage` during an active session to check your exact live hourly rate.",
    ]
    return "\n".join(lines)
