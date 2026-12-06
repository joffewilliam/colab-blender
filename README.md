# colab-blender

Offload headless Blender Cycles renders, bakes, rigs, and Python builds to Google Colab GPU virtual machines (VMs) from your terminal or AI coding agent.

`colab-blender` wraps [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) with the production safeguards needed for real Blender workloads: chunked transfers with SHA-256 verification, GPU-accelerated OpenImageDenoise (OIDN), isolated per-worker state for multi-GPU fleets, frame validation, and guaranteed VM teardown.

## What this repository includes

- **CLI tool (`colab-blender`)**: six subcommands (`configure`, `doctor`, `pack`, `render`, `exec`, `stop`) written with Python standard-library runtime dependencies (optional Pillow for pixel validation).
- **Agent skill (`skills/colab-blender/`)**: drop-in `SKILL.md` runbook for Codex, Claude Code, Antigravity, and Claude.ai with adaptive multiple-choice setup (shows GPU specs, approximate compute-unit costs, retry intervals, and safe probe counts, and asks only for choices you have not already stated).
- **Setup guide (`docs/setup.md`)**: full installation, OAuth2 and Application Default Credentials (ADC) authentication, Windows compatibility steps, GPU tiers, and troubleshooting.

## Quick start

Complete the one-time `google-colab-cli` installation and sign-in in [docs/setup.md](docs/setup.md), then install `colab-blender`:

```bash
# Install directly from GitHub (includes optional Pillow frame verification)
uv tool install "colab-blender[verify] @ git+https://github.com/joffewilliam/colab-blender.git"

# Or from a local clone
uv tool install ".[verify]"
# Or with pip inside a virtual environment
pip install ".[verify]"
```

Verify installation, sign-in, and compute-unit balance, and save your default GPU, retry interval, and safe probe count:

```bash
colab-blender doctor
colab-blender configure
```

Pack external textures and fonts into a compressed copy of your `.blend` file locally before renting any GPU:

```bash
colab-blender pack scene.blend scene_packed.blend
```

Render frames across one or more Colab GPUs:

```bash
colab-blender render scene_packed.blend \
  --frames 1..120 \
  --out ./renders \
  --gpu G4,L4,T4 \
  --workers 2 \
  --chunk 8 \
  --samples 64
```

Run a headless Blender Python script (procedural build, texture bake, rig check, or still render) on a Colab VM and sync the written files back:

```bash
colab-blender exec \
  --project-root . \
  --run examples/build_cube_demo.py \
  --gpu L4,T4 \
  --out ./colab_out
```

## Key safeguards

- **No local credential leaks**: authentication stays inside `google-colab-cli` (OS keyring for OAuth2 or `gcloud` ADC). No API keys, OAuth tokens, or client secrets are stored in the project or uploaded to the VM.
- **Chunked transfers with SHA-256 checks**: `google-colab-cli` uploads files as base64 JSON through Colab's Jupyter Contents API. `colab-blender` automatically splits uploads into 14 MB chunks and downloads into 20 MB chunks, reassembles them, and verifies SHA-256 digests on both ends.
- **Fast GPU denoising on Colab**: Colab Linux VMs typically lack `nvoptix.bin` for the OptiX denoiser, while CPU OIDN stalls on low vCPU counts. `colab-blender` enables OptiX or CUDA raytracing paired with GPU-accelerated OpenImageDenoise (`denoising_use_gpu = True`) by default.
- **Multi-VM isolation and resumability**: each worker uses its own `--config` session file so concurrent threads never race on `~/.config/colab-cli/sessions.json`. Already-rendered valid frames are skipped on reruns, and reused VMs salvage finished frames before starting new chunks.
- **Dual-layer VM teardown**: every worker stops its VM in a `finally` block (including on `Ctrl+C`) and spawns a detached local watchdog process that runs `colab stop` after `--max-hours` even if your terminal or agent process crashes.

## Command reference

| Command | Purpose |
| --- | --- |
| `colab-blender configure` | Save default GPU order, retry interval (`30`/`45`/`60` s), safe probe count (`1`-`3`), primary GPU wait window, and watchdog hours interactively or via flags. |
| `colab-blender doctor` | Check Python, `colab` CLI, authentication, active sessions, compute units, Pillow, and local Blender. |
| `colab-blender pack IN OUT` | Pack external resources into a compressed copy of a `.blend` file without modifying the source. |
| `colab-blender render` | Render a single `.blend` file or a multi-shot `--manifest` across 1..N Colab GPUs. |
| `colab-blender exec` | Upload project files and optional Blender extensions, run Blender Python scripts, and download changed files. |
| `colab-blender stop` | Stop named sessions (or `--all` tracked sessions) and cancel their local safety watchdogs. |

Run `colab-blender <command> --help` for every flag. See [examples/manifest.example.json](examples/manifest.example.json) for the multi-shot render manifest format and [docs/architecture.md](docs/architecture.md) for internals.

## Install the agent skill

Copy the `skills/colab-blender` folder into the location where your agent reads skills:

| Agent | Destination |
| --- | --- |
| Antigravity (project) | `<project>/.agents/skills/colab-blender` |
| Antigravity (global) | `~/.gemini/config/skills/colab-blender` |
| Codex (user) | `~/.agents/skills/colab-blender` |
| Codex (project) | `<project>/.agents/skills/colab-blender` |
| Claude Code (user) | `~/.claude/skills/colab-blender` |
| Claude Code (project) | `<project>/.claude/skills/colab-blender` |
| Claude.ai | Upload a ZIP of `skills/colab-blender` whose root contains `SKILL.md` |

## Testing

To run the unit test suite and secret-leak audit:

```bash
pytest
```

## License

MIT. See [LICENSE](LICENSE).
