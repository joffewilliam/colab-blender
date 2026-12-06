# Setup checklist

Follow these steps in order when configuring a machine for `colab-blender`.

## 1. Install `google-colab-cli`

macOS / Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install google-colab-cli
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv tool install google-colab-cli
uv tool update-shell
```

Open a new terminal and confirm `colab version` succeeds. On Windows, ensure `%USERPROFILE%\.local\bin` is on `PATH` and set `PYTHONIOENCODING=utf-8` whenever calling `colab` directly.

## 2. Authenticate without storing keys in the project

Choose one method:

- **OAuth2 (default, personal workstation)**:
  1. Run `colab sessions`.
  2. Open the printed Google authorization URL, approve access, and paste the authorization code back into the terminal.
  3. Token is cached in the OS keyring (Windows Credential Locker, macOS Keychain, or Linux SecretService).

- **Application Default Credentials (headless Linux / SSH / locked keyring)**:
  1. Install Google Cloud CLI (`gcloud`).
  2. Run:

     ```bash
     gcloud auth application-default login \
       --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
     ```

  3. Pass `--auth adc` to `colab-blender` or export `COLAB_BLENDER_AUTH=adc`.

Do not run `colab auth` to fix CLI 401/403 errors; `colab auth` only injects credentials inside a running VM.

## 3. Install `colab-blender`

```bash
uv tool install "colab-blender[verify] @ git+https://github.com/joffewilliam/colab-blender.git"
```

## 4. Verify

```bash
colab-blender doctor
```

Confirm:
- `colab CLI` resolves
- `Colab auth` succeeds
- `Colab usage` reports available compute units for your target GPU tier
- Zero unexpected active sessions are running
