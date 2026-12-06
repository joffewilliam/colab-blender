# Architecture

`colab-blender` separates local orchestration, Colab CLI transport, remote VM execution, and local verification into independent modules.

```text
Local host                                    Google Colab Linux VM
──────────                                    ─────────────────────
cli.py
 ├── render.py  ──► colab_client.py ──colab──► /content/cb_remote_worker.py
 │                   (isolated --config,        ├── Blender X.Y.Z Linux x64 + apt libs
 │                    14 MB chunked upload,     ├── /content/cb_cycles_runner.py
 │                    20 MB chunked download,   │    (OptiX -> CUDA + GPU OIDN)
 │                    SHA-256 verification)     └── detached subprocess + timeout
 ├── run_script.py ──────────────────────────► /content/cb_job.sh
 │                                              └── headless Blender script chain + diff tar
 ├── pack.py (local Blender pack_all)
 ├── validate.py (PNG/JPEG/EXR checks)
 ├── guard.py (detached local stop watchdog)
 └── doctor.py (preflight diagnostics)
```

## Design decisions

### Isolated per-worker CLI state

`google-colab-cli` stores active session records in `~/.config/colab-cli/sessions.json`. Concurrent worker threads that share one state file can overwrite each other's session entries. Each `ColabSession` passes `--config ~/.config/colab-cli/colab-blender/sessions-<name>.json` before the subcommand so parallel workers remain isolated.

### Chunked SHA-256 transfers

`google-colab-cli` uploads and downloads files as base64-encoded JSON over Jupyter's `/api/contents` endpoint. Large `.blend` scenes and frame archives exceed proxy body limits or trigger SSL resets. `ColabSession.upload_file` splits files larger than 14 MB into parts, reassembles them with `cat`, and verifies the remote `sha256sum`. `ColabSession.download_file` splits remote files larger than 20 MB with `split`, downloads each chunk with retries, concatenates locally into a `.downloading` temp file, verifies SHA-256, and atomically replaces the target path. On reused `--keep` sessions, identical files skip re-upload by comparing SHA-256 digests first.

### Detached remote jobs and keep-alive polling

Long single `colab exec` calls can drop on network blips or silence timeouts. Both `render` and `exec` launch Blender inside a detached process group (`start_new_session=True` / `nohup setsid`) wrapped with Linux `timeout`, then poll status every 15-30 seconds with short `colab exec` calls. Polling serves two purposes: it survives transient connection drops without killing Blender, and it keeps the Colab kernel active so the backend doesn't idle-reap a busy VM.

### GPU detection and denoising on Colab VMs

`cb_cycles_runner.py` tries `OPTIX` first, then `CUDA`, enables only matching GPU devices, and disables CPU so slow host vCPUs never stall Cycles tiles. If no GPU is detected and `--allow-cpu` isn't set, the job fails closed before rendering. By default, denoising uses `OPENIMAGEDENOISE` with `denoising_use_gpu = True` because Colab Linux VMs usually lack `nvoptix.bin` for the OptiX denoiser and CPU OIDN takes tens of seconds per frame on 2 vCPUs.

### Dual-layer session teardown

Colab VMs can continue billing for hours if the local terminal or agent dies mid-run. Every allocated session registers a detached local watchdog (`guard.py`) that sleeps for `--max-hours` and calls `colab stop -s <session>` even if the parent process crashes. Normal exit, errors, and `Ctrl+C` stop sessions immediately in `finally` blocks and terminate the corresponding guard PID.
