# ImageGen — Project Rules

Local-only image generation app (txt2img, img2img, LoRA management, history).
Design: `docs/superpowers/specs/2026-11-16-imagegen-foundation-design.md`. Plans: `docs/superpowers/plans/`.

## Architecture map — read first
- **Before changing the main flow, read `ARCHITECTURE.md`.** The main flow is anything on the Generate path:
  API routes, the job queue/worker, engine pipelines, LoRA, preview/progress events, storage writes, the WebSocket, or the frontend generate view.
  It holds the System Architecture and the Generate sequence diagrams, plus the implemented/planned status of each component.
- If the code disagrees with the map, trust the code, and say so.
- After finishing a major feature or a plan task that changes that flow, run `/flow-mapper` to regenerate `ARCHITECTURE.md`, then commit it together with the change.

## Hardware (hard limits)
- Windows 11, **NVIDIA RTX 4060 Laptop GPU, 8 GB VRAM**, single GPU, single user.
- Every default must run without OOM on 8 GB. When you add a feature, state its VRAM impact.
- Model families supported: **SD1.5 and SDXL** (incl. Pony/Illustrious). No Flux/SD3 unless a new spec says so.

## Architecture
```
backend/imagegen/
  domain.py  Shared pure types (ModelFamily, GenerationRequest, LoraSpec, ...). Imports nothing from imagegen.
  config.py  Settings dataclasses + TOML loading.   main.py  App factory, lifespan wiring, static mounts.
  api/       FastAPI routers, WebSocket, pydantic schemas. No torch/diffusers imports.
  jobs/      Job queue, the single GPU worker thread, event bus (thread -> asyncio).
  engine/    diffusers only: pipeline manager, memory policy, txt2img, img2img, LoRA, preview.
  registry/  Scans models/, detects family (SD1.5/SDXL) and type from safetensors headers.
  storage/   SQLite history, output files, PNG metadata, thumbnails, migrations/.
frontend/    Vanilla JS ES modules + CSS, served statically. No framework, no build step.
models/ data/ outputs/   Runtime data, gitignored. Never commit weights or outputs.
```
Dependency direction (one way only):
- `api -> jobs -> engine`; `api -> storage`, `api -> registry`; `jobs -> storage` (to record results).
- Every layer may import `imagegen.domain` and `imagegen.config`. `api` builds `GenerationRequest` from `domain`, never from `engine`.
- `engine` must NOT import FastAPI, `storage`, `jobs` or `registry` (ids are resolved to paths in `api` via `registry`).
- Only `main.lifespan` wires everything together, and it imports `engine` lazily.
- `engine` takes plain dataclasses in and returns PIL images + metadata out, and reports progress through a callback.
- Only the GPU worker thread in `jobs` may call into `engine`. Request handlers never run inference.

## VRAM / inference rules
- `torch_dtype=torch.float16` always. `pipe.enable_vae_slicing()` always.
- SDXL: `pipe.enable_model_cpu_offload()`. SD1.5: `.to("cuda")` (offload is a config option). Never call `.to("cuda")` on a pipeline that uses cpu offload.
- `enable_sequential_cpu_offload()` is a fallback only, never the default.
- Enable VAE tiling when width or height > `memory.vae_tiling_above_px` (1024).
- Keep **one checkpoint** loaded. Switching: drop references, `gc.collect()`, `torch.cuda.empty_cache()`, then load.
- img2img reuses the loaded components via `AutoPipelineForImage2Image.from_pipe(...)`. Never load the weights twice.
- SDXL VAE: use `models/vae/sdxl-vae-fp16-fix` if present, otherwise upcast the VAE to fp32 (avoids NaN/black images).
- Attention: PyTorch SDPA (the default). Do not add xformers or bitsandbytes.
- Catch `torch.cuda.OutOfMemoryError` per job: free memory, mark the job failed with a clear message, keep the worker alive.
- Respect `memory.max_pixels`; reject larger requests in `api` validation.
- LoRA: peft adapters (`load_lora_weights(adapter_name=...)`, `set_adapters`). Reject a LoRA whose family differs from the loaded checkpoint. Unload/disable adapters between jobs that don't use them.

## Offline rules
- No network calls at runtime. Set `HF_HUB_OFFLINE=1` before importing diffusers/transformers.
- Load checkpoints with `from_single_file(path, config=<models/configs/{sd15|sdxl}>, local_files_only=True)`.
- `scripts/fetch_configs.py` is the only code allowed to touch the network, and it runs only at setup.
- Frontend: no CDN links. Vendor any asset into `frontend/assets/`.

## Server
- Bind `127.0.0.1` only. Run uvicorn with `workers=1`, because GPU state lives in-process.
- Settings: `config/settings.toml` (committed defaults) + `config/settings.local.toml` (gitignored override).

## Stub convention (skeleton phase)
- Unimplemented functions have a docstring with three sections, `Chức năng:` / `Hướng dẫn cài đặt:` / `Lưu ý kỹ thuật:`, and end with a typed placeholder `return`.
- When you implement a function: follow its `Hướng dẫn cài đặt` steps, then **delete that section** and keep a normal docstring. `/flow-mapper` uses that section as the stub marker.
- torch/diffusers are imported only under `TYPE_CHECKING` or lazily inside functions, so the app and tests import without them.

## Conventions
- Python 3.13, venv at `.venv`. Lint with `ruff check backend`.
- Tests: `pytest` (in `backend/tests/`, mirrors the package layout). Tests that need a real GPU and weights are marked `@pytest.mark.gpu` and are skipped by default (`pytest -m gpu` runs them). Unit tests use a fake engine, so the queue and API can be tested without CUDA.
- Outputs: `outputs/YYYY-MM-DD/<id>.png`, with generation params embedded in the PNG text chunk and stored in SQLite.
- Windows paths: use `pathlib`, never hard-coded separators.
- `data/` and `outputs/` are fully gitignored (private prompts/images). The app must create every
  runtime directory itself at startup (`mkdir(parents=True, exist_ok=True)`); never rely on them existing in the repo.
- `.claude/` is gitignored. Never commit secrets, logs, databases, or weights (see `.gitignore`).
