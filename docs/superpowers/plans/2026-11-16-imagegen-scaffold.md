# ImageGen Scaffold Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dựng khung thư mục rỗng và các file cấu hình nền tảng cho ImageGen, chưa viết logic.

**Architecture:** Backend là package Python `imagegen` trong `backend/`, chia 5 module (`api`, `jobs`, `engine`, `registry`, `storage`). Frontend tĩnh trong `frontend/`, do FastAPI serve. Dữ liệu runtime (`models/`, `data/`, `outputs/`) nằm ngoài code và bị gitignore.

**Tech Stack:** Python 3.13, PyTorch (CUDA wheel), diffusers, transformers, accelerate, peft, FastAPI, uvicorn, SQLite (stdlib), JS thuần (ES modules).

**Spec:** `docs/superpowers/specs/2026-11-16-imagegen-foundation-design.md`

## Global Constraints
- Chỉ bind `127.0.0.1`; uvicorn `workers=1`.
- Lúc chạy không có network: `HF_HUB_OFFLINE=1`, `local_files_only=True`.
- Mặc định fp16; `enable_vae_slicing()` luôn bật; SDXL dùng `enable_model_cpu_offload()`.
- Mỗi lúc tối đa một checkpoint trong VRAM.
- Frontend không có bước build, không dùng framework.

## Review Focus
- Thư mục `models/`, `data/`, `outputs/` có trong repo (qua `.gitkeep`) nhưng nội dung bên trong bị ignore.
- File `.safetensors`/`.ckpt` không bao giờ lọt vào git, dù nằm ở đâu.
- `requirements.txt` cài ra torch **bản CUDA**, không phải bản CPU.

## Cấu trúc thư mục

```
D:\ImageGen
├── CLAUDE.md                      quy chuẩn kiến trúc + giới hạn phần cứng
├── README.md
├── .gitignore
├── requirements.txt               dependency lúc chạy (torch CUDA qua extra-index)
├── requirements-dev.txt           pytest, ruff, httpx
├── pyproject.toml                 cấu hình ruff + pytest
├── config/
│   └── settings.toml              config mặc định (commit); settings.local.toml bị ignore
├── backend/
│   ├── imagegen/
│   │   ├── main.py                (sau) app factory, mount frontend
│   │   ├── config.py              (sau) nạp settings.toml
│   │   ├── api/                   HTTP routers + WebSocket + pydantic schemas
│   │   ├── jobs/                  hàng đợi, GPU worker thread, event bus
│   │   ├── engine/                diffusers: pipeline manager, chính sách bộ nhớ, txt2img/img2img, LoRA, preview
│   │   ├── registry/              quét models/, nhận diện dòng model, catalog checkpoint/LoRA/VAE
│   │   └── storage/               SQLite (history), file output, metadata PNG, thumbnail, migrations/
│   └── tests/                     cùng cấu trúc với imagegen/
├── frontend/
│   ├── index.html                 (sau)
│   ├── css/
│   ├── js/{api,state,views,components}/
│   ├── assets/
│   └── package.json               chỉ để chạy tool dev (eslint/prettier), không build
├── models/                        người dùng đặt weights vào đây (bị ignore)
│   ├── checkpoints/  loras/  vae/  configs/
├── data/                          imagegen.db, uploads/, thumbs/ (bị ignore)
├── outputs/                       ảnh PNG theo ngày (bị ignore)
├── scripts/                       fetch_configs.py, run.ps1 (sau)
└── docs/superpowers/{specs,plans}/
```

### Task 1: Khung thư mục + .gitignore

**Files:** toàn bộ cây thư mục ở trên, `__init__.py` rỗng, `.gitkeep`, `.gitignore`

- [x] Tạo cây thư mục, `__init__.py` trong mọi package backend, `.gitkeep` trong mọi thư mục dữ liệu và frontend
- [x] Viết `.gitignore`: ignore nội dung `models/**`, `data/**`, `outputs/**`, chừa `.gitkeep`; ignore `*.safetensors *.ckpt *.pt *.bin` ở mọi nơi, `.venv/`, `__pycache__/`, `node_modules/`, `config/settings.local.toml`
- [x] Kiểm tra (sau `git init`): `git check-ignore -v models/checkpoints/x.safetensors outputs/a.png` phải in ra rule khớp; `git status --short` phải liệt kê các file `.gitkeep`

### Task 2: Dependency + config

**Files:** `requirements.txt`, `requirements-dev.txt`, `pyproject.toml`, `config/settings.toml`, `frontend/package.json`

- [x] Viết các file trên
- [x] Kiểm tra: `python -c "import tomllib;tomllib.load(open('config/settings.toml','rb'));tomllib.load(open('pyproject.toml','rb'))"` thoát với mã 0
- [ ] Kiểm tra (khi cài): `python -m venv .venv`, `.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt`, sau đó `python -c "import torch;print(torch.cuda.is_available(), torch.version.cuda)"` → `True <phiên bản>`

### Task 3: CLAUDE.md + README

- [x] Viết `CLAUDE.md` (bố cục, hướng phụ thuộc, quy tắc VRAM, quy tắc offline, cách test)
- [x] Viết `README.md` (cài đặt, chỗ đặt weights)

## Roadmap — mỗi mục là một plan riêng, viết sau khi duyệt khung
1. **Foundation:** `config.py`, `main.py` (FastAPI + serve static), `storage` (schema SQLite + migrations), healthcheck
2. **Registry:** quét `models/`, đọc header safetensors để phân biệt SD1.5/SDXL và LoRA, `scripts/fetch_configs.py`
3. **Engine:** pipeline manager (load/unload, chính sách bộ nhớ), txt2img, img2img qua `from_pipe`, preview
4. **Jobs + WS:** hàng đợi, GPU worker thread, hủy job, event bus → WebSocket
5. **LoRA:** áp dụng/gỡ adapter, kiểm tra tương thích, API + UI
6. **Frontend:** các view txt2img/img2img/LoRA/history
7. **History:** tìm kiếm, phân trang, tạo lại từ thông số cũ, xóa
