---
name: colab-blender
description: >-
  Offload headless Blender Cycles renders, texture bakes, rigging, and Python builds to
  Google Colab GPU VMs using `colab-blender` and `google-colab-cli`. Use when setting up
  or configuring a Colab Blender pipeline, rendering animations or stills on remote GPUs,
  running heavy Blender scripts off the local machine, or troubleshooting Colab GPU
  rendering and billing safety.
---

# Colab Blender pipeline

Offload heavy Blender work (Cycles animation renders, texture bakes, rigging, procedural builds, and validation checks) to Google Colab GPU virtual machines (VMs) through `colab-blender` and `google-colab-cli`.

## Interactive install and setup (ask only what is missing)

Run this setup flow automatically whenever the user asks to **install**, **set up**, or **configure** `colab-blender`, or before the first run when `colab-blender configure --show` reports no saved defaults file. Do not finish an install without configuring defaults unless the user already has a saved profile or declined configuration.

### Rule: skip what the user already stated

1. Read the user's request carefully and extract any choices they already gave (for example GPU target, retry interval, probe threads, primary GPU wait window, or max hours).
2. Check whether saved defaults already exist:

   ```bash
   colab-blender configure --show
   ```

3. Build a single multiple-choice prompt **containing only the settings the user has not specified yet**. Do not re-ask anything already answered in the prompt. If every setting is already specified, skip the questions and save directly.
4. Use your agent's native multiple-choice UI when available (`AskUserQuestion` in Claude Code, `ask_question` in Antigravity), or a concise numbered list if no picker tool exists.

### Questions to include (only for unspecified settings)

1. **Target GPU or fallback order** (always list single-GPU targets first in this exact order, then fallbacks, with specs and approximate cost; note that Colab rates vary dynamically and assume 100 CU ≈ $9.99):
   - `G4` only — NVIDIA RTX PRO 6000 Blackwell (96 GB, OptiX RT, ~8.5-11.0 CU/hr / ~$0.85-$1.10/hr).
   - `A100` only — NVIDIA A100 (40/80 GB, CUDA / no RT cores, ~6.8-15.0 CU/hr / ~$0.68-$1.50/hr).
   - `T4` only — NVIDIA T4 (15-16 GB, OptiX/CUDA, ~1.1-1.7 CU/hr / ~$0.11-$0.17/hr).
   - `L4` only — NVIDIA L4 (24 GB Ada, OptiX RT, ~3.0-4.8 CU/hr / ~$0.30-$0.48/hr).
   - `G4,L4` — G4 (96 GB) -> fallback L4 (24 GB).
   - `L4,T4` — L4 (24 GB) -> fallback T4 (16 GB).
   - `G4,L4,T4` — G4 (96 GB) -> fallback L4 (24 GB) -> fallback T4 (16 GB).
   - `CPU` only — High-RAM CPU (8 vCPU, ~0.26 CU/hr / ~$0.03/hr; non-Cycles builds and checks).
   *(See [references/gpu-tiers.md](./references/gpu-tiers.md) for the full table including `H100`.)*

2. **Retry interval on `503 Service Unavailable`**:
   - `30` seconds *(Recommended)* — responsive recovery without aggressive polling.
   - `45` seconds — balanced polling for longer waits.
   - `60` seconds — conservative polling to minimize request volume.

3. **Concurrent acquisition probes per worker (hard-capped at 3)**:
   - `1` probe *(Safest — Recommended for L4/T4)* — zero duplicate-VM risk and lowest rate-limit risk.
   - `2` probes *(Recommended for scarce G4)* — staggered 1.5 s burst; any extra VM that succeeds stops immediately, and HTTP 429 automatically steps back down to 1 probe.
   - `3` probes *(Upper safe cap)* — fastest grab for scarce G4 slots; higher chance of transient 429 backoff.

4. **Wait on primary GPU before falling back** *(ask only when the selected GPU list has a fallback, such as `G4,L4` or `L4,T4`)*:
   - `0` minutes — fall back immediately on the first `503`.
   - `5` minutes *(Recommended for `G4,L4`)* — poll only the primary GPU for 5 minutes before accepting fallback.
   - `15` minutes — hold out longer for the primary GPU before falling back.

5. **Safety watchdog limit (`--max-hours`)**:
   - `2` hours — short test or preview runs.
   - `4` hours *(Recommended)* — standard render batches.
   - `6` hours — long multi-shot renders.

### Apply and verify

Save the combined choices (user-specified + answered) in one non-interactive command:

```bash
colab-blender configure \
  --gpu <gpu> \
  --retry-seconds <retry> \
  --probe-threads <probes> \
  --primary-wait-minutes <wait> \
  --max-hours <hours>
```

Then run the preflight check:

```bash
colab-blender doctor
```

If `colab` is missing or unauthenticated, follow [references/setup-checklist.md](./references/setup-checklist.md).

## Core workflows

### Pack before renting a GPU

Always pack external textures and fonts locally first so remote Linux VMs receive a self-contained `.blend`:

```bash
colab-blender pack scene.blend scene_packed.blend
```

### Render a packed `.blend` across 1..N Colab GPUs

Saved defaults apply automatically; pass flags only to override for a specific run:

```bash
colab-blender render scene_packed.blend \
  --frames 1..120 \
  --out ./renders \
  --workers 2 \
  --chunk 8 \
  --samples 64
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
  --out ./colab_out
```

Key options:

- `--blend <rel_path>`: opens a `.blend` file before running each script.
- `--extension <local_dir>`: uploads and installs a Blender extension into `/root/.config/blender/<major.minor>/extensions/blender_org/<name>`.
- `--env KEY=VALUE`: passes explicit variables to the remote Blender process without leaking local environment secrets.
- `--keep`: leaves the VM running for iterative reruns (the `--max-hours` local watchdog still stops it automatically).
- `--no-apply`: keeps downloaded outputs inside `--out/<timestamp>/files/` without overwriting files in `--project-root`.

### Stop sessions manually

```bash
colab-blender stop --all
colab sessions
```

## Mandatory safety rules

1. **Never store or upload secrets.** Keep OAuth tokens in the OS keyring (`oauth2`) or `gcloud` ADC (`--auth adc`). Never pass API keys, `~/.config/colab-cli/`, or credential files via `--input`, `--extra`, or `--env`.
2. **Never exceed 3 probe threads.** `colab-blender` enforces a hard cap of `3`, staggers probes by 1.5 s, immediately stops any duplicate VM that wins the same round, and steps down to `1` probe on HTTP 429.
3. **Always keep `--max-hours` set.** Colab VM idle release is unreliable; an unguarded VM can bill for hours if the terminal or agent dies.
4. **Never upload large files directly with `colab upload`.** Use `colab-blender`, which splits uploads at 14 MB and downloads at 20 MB with SHA-256 verification.
5. **Confirm zero leaked VMs after every job.** Run `colab sessions` after finishing and verify no unintended VMs remain active.
6. **Verify outputs before reporting done.** Check `render_summary.json`, inspect downloaded logs, and visually verify sample rendered frames.

## Troubleshooting

Read [references/troubleshooting.md](./references/troubleshooting.md) for Windows encoding errors, GPU `Service Unavailable` behavior, concurrent session caps, slow denoising, or upload resets.
