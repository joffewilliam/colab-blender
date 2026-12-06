---
name: colab-blender
description: >-
  Offload headless Blender Cycles renders, texture bakes, rigging, and Python builds to
  Google Colab GPU VMs using `colab-blender` and `google-colab-cli`. Use when setting up
  a Colab Blender pipeline, rendering animations or stills on remote GPUs, running heavy
  Blender scripts off the local machine, or troubleshooting Colab GPU rendering and billing safety.
---

# Colab Blender pipeline

Offload heavy Blender work (Cycles animation renders, texture bakes, rigging, procedural builds, and validation checks) to Google Colab GPU virtual machines (VMs) through `colab-blender` and `google-colab-cli`.

## Preflight before renting any VM

1. Verify local installation, authentication, and active sessions:

   ```bash
   colab-blender doctor
   ```

2. If `colab` is missing or unauthenticated, follow [references/setup-checklist.md](./references/setup-checklist.md) before allocating a VM.
3. If `colab-blender doctor` reports existing active sessions, confirm with the user before stopping or reusing them.
4. Pack external textures and fonts locally before allocating any billable GPU:

   ```bash
   colab-blender pack scene.blend scene_packed.blend
   ```

## Core workflows

### Render a packed `.blend` across 1..N Colab GPUs

```bash
colab-blender render scene_packed.blend \
  --frames 1..120 \
  --out ./renders \
  --gpu G4,L4,T4 \
  --workers 2 \
  --chunk 8 \
  --samples 64 \
  --max-hours 4
```

Key options:

- `--frames`: accepts ranges (`1..120`), stepped ranges (`1..144:2` for animation on twos), or lists (`1,10,45`).
- `--manifest <file.json>`: renders multiple shots with per-shot `.blend` files, output subfolders, and sample counts.
- `--sub-workers 2`: runs two parallel Blender processes on a single 24 GB (`L4`) or 96 GB (`G4`) GPU to reduce scene-load idle time.
- Resumability: rerunning the same command skips frames that already exist and pass validation.
- Default denoiser: keep `--denoiser OPENIMAGEDENOISE` (GPU-accelerated OIDN). Colab Linux VMs usually lack `nvoptix.bin` for the OptiX denoiser, and CPU OIDN stalls on 2 vCPUs.

### Run Blender Python scripts on a Colab VM

Use `colab-blender exec` for procedural modeling, texture baking, rigging, automated checks, or still renders:

```bash
colab-blender exec \
  --project-root . \
  --input assets/ \
  --run scripts/build_asset.py \
  --run "scripts/check_asset.py --strict" \
  --gpu L4,T4 \
  --out ./colab_out \
  --max-hours 3
```

Key options:

- `--blend <rel_path>`: opens a `.blend` file before running each script.
- `--extension <local_dir>`: uploads and installs a Blender extension into `/root/.config/blender/<major.minor>/extensions/blender_org/<name>`.
- `--env KEY=VALUE`: passes explicit variables to the remote Blender process without leaking local environment secrets.
- `--keep`: leaves the VM running for fast iterative reruns (the `--max-hours` local watchdog still stops it automatically).
- `--no-apply`: keeps downloaded outputs inside `--out/<timestamp>/files/` without overwriting files in `--project-root`.

### Stop sessions manually

If you used `--keep` or need to force cleanup:

```bash
colab-blender stop --all
colab sessions
```

## Mandatory safety rules

1. **Never store or upload secrets.** Keep OAuth tokens in the OS keyring (`oauth2`) or `gcloud` ADC (`--auth adc`). Never pass API keys, `~/.config/colab-cli/`, or credential files via `--input`, `--extra`, or `--env`.
2. **Always set `--max-hours`.** Colab VM idle release is unreliable; an unguarded VM can bill for hours if the terminal or agent process dies.
3. **Never upload large files directly with `colab upload`.** Use `colab-blender`, which splits uploads at 14 MB and downloads at 20 MB with SHA-256 verification to avoid Jupyter proxy body limits.
4. **Isolate concurrent workers.** Always give each concurrent worker its own `--config` file (handled automatically by `colab-blender`). Never let parallel processes share `~/.config/colab-cli/sessions.json`.
5. **Confirm zero leaked VMs after every job.** Run `colab sessions` after finishing and verify no unintended VMs remain active.
6. **Verify outputs before reporting done.** Check the render summary (`render_summary.json`), inspect downloaded logs, and visually verify sample rendered frames.

## Troubleshooting

Read [references/troubleshooting.md](./references/troubleshooting.md) when encountering Windows encoding errors, GPU `Service Unavailable` responses, concurrent session caps, slow denoising, or broken uploads.
