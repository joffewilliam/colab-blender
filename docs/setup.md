# Setup guide

This guide covers everything required to run `colab-blender` on macOS, Linux, or Windows without storing API keys or OAuth tokens in any repository.

## Prerequisites

- **Google account with Google Colab**: a free account provides CPU runtimes and limited T4 access. For reliable GPU rendering (`L4`, `A100`, `H100`, or `G4`), you need Colab Pro, Colab Pro+, or Pay-As-You-Go compute units.
- **Python 3.10 or newer** for `colab-blender` (and Python 3.12+ for `google-colab-cli`; `uv` installs Python 3.12 automatically).
- **Optional**: local Blender (only needed for `colab-blender pack` if your `.blend` files reference external textures or fonts).

## Step 1: Install `uv` and `google-colab-cli`

`colab-blender` provisions and drives Colab VMs through Google's [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) tool.

### macOS and Linux

Install `uv` if you don't already have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Install `google-colab-cli`:

```bash
uv tool install google-colab-cli
```

Verify that the `colab` binary resolves:

```bash
colab version
```

### Windows (PowerShell)

The `google-colab-cli` README currently notes Linux and macOS only, but the tool runs natively on Windows with two requirements:

1. Add `%USERPROFILE%\.local\bin` to your user `PATH` (so `colab.exe` resolves in new terminals).
2. Set `PYTHONIOENCODING=utf-8` when invoking `colab.exe` from scripts (`colab-blender` sets this environment variable automatically on every subprocess call).

Install `uv` and `google-colab-cli`:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv tool install google-colab-cli
uv tool update-shell
```

Open a new PowerShell window and verify:

```powershell
colab version
```

### Alternative: install with `pip`

If you prefer not to use `uv`, install `google-colab-cli` into a Python 3.12+ environment:

```bash
pip install google-colab-cli
```

## Step 2: Sign in to Google Colab

Choose either OAuth2 (best for a personal workstation) or Application Default Credentials (best for headless Linux machines, SSH sessions, or environments without an unlocked OS keyring).

### Option A: OAuth2 sign-in (default, personal machines)

`google-colab-cli` bundles a public OAuth client configuration and caches your token in the operating system keyring (Windows Credential Locker, macOS Keychain, or Linux SecretService). You do not need to create a Google Cloud project or manage a secret file.

1. Run a read-only command to trigger the first-time sign-in flow:

   ```bash
   colab sessions
   ```

2. Open the printed Google authorization URL in your browser and approve access.
3. Copy the authorization code displayed on the landing page and paste it back into your terminal.
4. Confirm that `colab sessions` completes and prints your active sessions (or `No active sessions`).

### Option B: Application Default Credentials (`--auth adc`)

Use ADC on headless Linux hosts or whenever the OS keyring is locked or unavailable.

1. Install the [Google Cloud CLI (`gcloud`)](https://cloud.google.com/sdk/docs/install).
2. Mint ADC with all four scopes required by Colab's backend APIs:

   ```bash
   gcloud auth application-default login \
     --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
   ```

   Why all four scopes matter:
   - `userinfo.email` is required by `colab.research.google.com` (omitting it returns HTTP 401).
   - `colaboratory` grants access to Colab runtime APIs.
   - `openid` and `cloud-platform` are required by `gcloud` itself.

3. Test with ADC:

   ```bash
   colab --auth adc sessions
   ```

4. Tell `colab-blender` to use ADC by passing `--auth adc` or setting an environment variable:

   ```bash
   export COLAB_BLENDER_AUTH=adc
   ```

> **Note:** Do not confuse `colab` CLI authentication with `colab auth`. The `colab auth` subcommand injects GCP credentials inside a running Colab VM for BigQuery or Cloud Storage access; it does not fix local CLI 401/403 errors.

### Optional: disable the daily CLI update banner

Create or edit `~/.config/colab-cli/settings.json` to silence update prompts:

```json
{
  "enable_update_check": false
}
```

## Step 3: Install `colab-blender`

Clone the repository and install with `uv` (or `pip`):

```bash
git clone https://github.com/joffewilliam/colab-blender.git
cd colab-blender
uv tool install ".[verify]"
```

Or install directly from GitHub with `uv`:

```bash
uv tool install "colab-blender[verify] @ git+https://github.com/joffewilliam/colab-blender.git"
```

The `[verify]` extra installs Pillow so downloaded frames are decoded and checked for exact resolution and accidental all-black renders. Without Pillow, `colab-blender` still validates file signatures, non-trivial size, and PNG dimensions from headers.

## Step 4: Configure defaults and verify your setup

Run the interactive setup wizard to pick your target GPU (with specs and approximate costs shown), retry interval (`30`, `45`, or `60` seconds), safe multi-thread probe count (`1`-`3`), primary GPU wait window, and safety timeout:

```bash
colab-blender configure
```

You can pass flags for options you already know and add `--interactive` to be prompted only for the remaining choices:

```bash
colab-blender configure --gpu G4,L4 --retry-seconds 45 --interactive
```

Run the built-in diagnostic check:

```bash
colab-blender doctor
```

Expected healthy output:

```text
[ok]   Python 3.12.x
[ok]   colab CLI: ... (0.8.x)
[ok]   Colab auth: signed in, 0 active sessions.
[ok]   Colab usage: ...
[ok]   Pillow: installed (pixel decode and blank-frame checks enabled).
```

If `doctor` reports active sessions, stop any VM you don't need:

```bash
colab stop -s <session-name>
```

## Step 5: Run a smoke test

Run the bundled minimal demo script on a single T4 or L4 GPU to verify end-to-end provisioning, Blender Linux download, Cycles GPU rendering, download, and teardown:

```bash
colab-blender exec \
  --project-root . \
  --run examples/build_cube_demo.py \
  --gpu T4,L4 \
  --out ./smoke_out \
  --no-apply
```

After the command finishes:

1. Check `./smoke_out/<timestamp>/files/demo_render.png`.
2. Confirm zero VMs remain active:

   ```bash
   colab sessions
   ```

## Choosing GPUs and managing compute units

Google Colab compute-unit (CU) rates adjust dynamically by demand and RAM shape. The USD column assumes 100 CU ≈ $9.99 USD.

| Accelerator | Hardware | VRAM | Cycles backend | Approx. CU/hr | Approx. USD/hr | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `G4` | NVIDIA RTX PRO 6000 Blackwell | 96 GB | OptiX (RT cores) | ~8.5-11.0 | ~$0.85-$1.10 | Fastest for Cycles OptiX and `--sub-workers 2`. Scarce; pair with `L4` fallback (`--gpu G4,L4`). |
| `L4` | NVIDIA L4 | 24 GB | OptiX (RT cores) | ~3.0-4.8 | ~$0.30-$0.48 | Best speed-to-cost ratio and availability for production renders and multi-VM fleets. |
| `T4` | NVIDIA T4 | 15-16 GB | OptiX / CUDA | ~1.1-1.7 | ~$0.11-$0.17 | Cheapest GPU and widest availability. Good for previews, light scenes, and script builds. |
| `A100` | NVIDIA A100 | 40-80 GB | CUDA (no RT cores) | ~6.8-15.0 | ~$0.68-$1.50 | High VRAM, but slower per dollar than `L4`/`G4` on raytracing. |
| `H100` | NVIDIA H100 | 80 GB | CUDA (no RT cores) | ~15.0-18.0+ | ~$1.50-$1.80+ | Highest burn rate; lacks hardware RT cores. |
| `CPU` | High-RAM CPU (8 vCPU) | N/A | CPU | ~0.26 | ~$0.03 | Use `--gpu CPU --high-mem` for non-Cycles geometry builds or checks. |

Safe acquisition probing (`--probe-threads`):

- `1` (default): one request per round; zero risk of duplicate VMs.
- `2`: two staggered isolated probes (1.5 s apart); recommended for scarce `G4` slots. Any duplicate VM that succeeds in the same race window is stopped immediately, and HTTP 429 automatically steps back down to `1` probe.
- `3`: maximum safe cap enforced by `colab-blender`.

Check your live rate and balance at any time:

```bash
colab usage
```

## Security and credential hygiene

Never commit any of the following files to any repository:

- `~/.config/colab-cli/` (session tokens, session metadata, history logs)
- `~/.colab-cli-oauth-config.json` or custom OAuth client JSON files
- `~/.config/gcloud/application_default_credentials.json`
- `.env` files or third-party tokens (such as Hugging Face tokens)

`colab-blender` never copies local credentials onto the Colab VM. Only the `.blend` files, scripts, explicitly listed `--input`/`--extra` files, and explicit `--env KEY=VALUE` pairs are transmitted to the remote runtime.

## Troubleshooting

- **`UnicodeEncodeError` on Windows**: set `PYTHONIOENCODING=utf-8` when running `colab` directly (`colab-blender` already sets it).
- **`Service Unavailable` when requesting `G4` or `L4`**: capacity is temporarily full. Pass a fallback list such as `--gpu G4,L4,T4` and set `--acquire-hours`. Failed allocation attempts bill zero compute units.
- **`Allocation refused` or `TooManyAssignmentsError`**: you hit your Colab account's concurrent VM cap. Reduce `--workers` or stop idle sessions shown by `colab sessions`.
- **Upload or download SSL reset on large files**: `colab-blender` automatically splits uploads at 14 MB and downloads at 20 MB with SHA-256 verification. Do not pass raw multi-hundred-megabyte files directly to `colab upload`.
- **Slow denoising or OptiX denoiser error**: keep the default `--denoiser OPENIMAGEDENOISE`, which uses GPU-accelerated OIDN. Colab Linux VMs typically lack `nvoptix.bin` for the OptiX denoiser.
- **Blender download failure on a mirror**: `colab-blender` rotates across four official Blender mirrors automatically. Pass `--blender-version 4.5.0` (or `--blender-url <url>`) if you need a specific release.
