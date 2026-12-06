# Troubleshooting

## `401` / `403` or `No valid default credentials`

- If using `oauth2`: run `colab sessions` interactively in a human terminal to complete the browser consent code flow.
- If using `adc`: re-run `gcloud auth application-default login` with all four scopes (`openid`, `cloud-platform`, `userinfo.email`, `colaboratory`). Missing `userinfo.email` causes HTTP 401 on `colab.research.google.com`.
- Check identity and scopes with `colab whoami`.

## `UnicodeEncodeError` on Windows

Set `PYTHONIOENCODING=utf-8` in the shell when invoking `colab.exe` directly. `colab-blender` sets this automatically for every subprocess.

## `Service Unavailable` (503) on `G4` or `L4`

GPU capacity is temporarily exhausted in your region. Failed `colab new` calls bill zero compute units.

- Pass a fallback chain: `--gpu G4,L4,T4`.
- Increase `--acquire-hours` if you want to wait for a G4 slot.
- Always run `colab stop -s <name>` after a failed `colab new` because partial assignments can linger (`colab-blender` does this automatically).

## `TooManyAssignmentsError` or `Allocation refused (precondition failed)`

Your Colab account hit its concurrent VM cap (for example 2-4 GPUs or 3 CPU runtimes depending on tier).

- Run `colab sessions` and stop any idle sessions.
- Reduce `--workers` to fit within your account's concurrency limit.

## SSL reset or 413 error during upload or download

`google-colab-cli` transmits files as base64 JSON through Jupyter's `/api/contents` API. Files larger than ~20 MB frequently fail over single requests.

- Use `colab-blender` instead of raw `colab upload` / `colab download`.
- `colab-blender` chunks uploads at 14 MB and downloads at 20 MB and verifies SHA-256 checksums on both sides.

## Denoising takes 30-60s per frame or OptiX denoiser fails

Colab Linux VMs usually lack `nvoptix.bin`, which breaks the OptiX denoiser, while CPU OpenImageDenoise runs slowly on 2 vCPUs.

- Keep `--denoiser OPENIMAGEDENOISE` (default). `colab-blender` sets `scene.cycles.denoising_use_gpu = True` so OpenImageDenoise runs on CUDA in under a second per 1080p frame.

## Blender fails to launch on Colab with missing `libXi` / `libGL`

Headless Debian/Ubuntu Colab VMs omit X11 and OpenGL runtime libraries. `colab-blender` installs `libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 libsm6 libegl1 libglu1-mesa` automatically during setup.

## Rendered frames fail blank check on deliberate fade-to-black shots

Pass `--allow-blank` when rendering fades that legitimately start or end on pure black frames.
