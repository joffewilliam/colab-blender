# Google Colab GPU specs and approximate costs

Google Colab does not publish a fixed rate card; compute-unit (CU) burn rates vary dynamically with backend demand and RAM shape. The USD column assumes the standard baseline of 100 CU ≈ $9.99 USD. Run `colab usage` while a session is active to read your exact live hourly rate.

| GPU | Hardware | VRAM | Architecture & Cycles backend | Approx. CU/hr | Approx. USD/hr | Best for |
| --- | --- | --- | --- | --- | --- | --- |
| `G4` | NVIDIA RTX PRO 6000 Blackwell | 96 GB | Blackwell (RT cores -> OptiX) | ~8.5-11.0 | ~$0.85-$1.10 | Heavy production Cycles renders, `--sub-workers 2`. Scarce capacity; pair with `L4` fallback. |
| `L4` | NVIDIA L4 | 24 GB | Ada Lovelace (RT cores -> OptiX) | ~3.0-4.8 | ~$0.30-$0.48 | Best speed-to-cost ratio and availability for Cycles fleets (`--workers 2..4`). |
| `T4` | NVIDIA T4 | 15-16 GB | Turing (RT cores -> OptiX / CUDA) | ~1.1-1.7 | ~$0.11-$0.17 | Cheapest GPU, widest availability. Good for previews, light scenes, and script runs. |
| `A100` | NVIDIA A100 | 40 GB / 80 GB | Ampere (no RT cores -> CUDA) | ~6.8-15.0 | ~$0.68-$1.50 | Huge memory-bound meshes; slower per dollar on raytracing than `L4` or `G4`. |
| `H100` | NVIDIA H100 | 80 GB | Hopper (no RT cores -> CUDA) | ~15.0-18.0+ | ~$1.50-$1.80+ | Rarely cost-effective for Cycles because it lacks hardware RT cores. |
| `CPU` | High-RAM CPU (8 vCPU) | N/A | x86_64 CPU | ~0.26 | ~$0.03 | Pure Python geometry builds, rigging, and verification checks without Cycles. |

## Safe acquisition probe limits

| `--probe-threads` | Behavior | Recommended when |
| --- | --- | --- |
| `1` | One request per retry round. Zero risk of duplicate VMs. | Default for `L4`, `T4`, or `CPU`. |
| `2` | Two isolated probes staggered by 1.5 s. Any extra VM that wins is stopped immediately; HTTP 429 steps down to `1`. | Scarce `G4` slots during busy hours. |
| `3` | Maximum safe cap enforced by `colab-blender`. | Fastest grab for `G4`; higher chance of transient 429 backoff. |
