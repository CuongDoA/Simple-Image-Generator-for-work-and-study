# ImageGen

Ứng dụng tạo ảnh chạy local (SD1.5 / SDXL), FastAPI + diffusers + JS thuần.

> Trạng thái: mới có khung thư mục, chưa có logic.

## Cài đặt (Windows, PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"   # phải ra True
```

## Đặt weights
| Loại | Thư mục |
|---|---|
| Checkpoint `.safetensors` | `models/checkpoints/` |
| LoRA `.safetensors` | `models/loras/` |
| VAE (vd. `sdxl-vae-fp16-fix`) | `models/vae/` |
| Config diffusers (cho chế độ offline) | `models/configs/` — tạo bằng `scripts/fetch_configs.py` (sẽ có sau) |

Mẹo cho GPU 8 GB: trong NVIDIA Control Panel, đặt **CUDA – Sysmem Fallback Policy = Prefer No Sysmem Fallback**. Khi đó lúc tràn VRAM, app báo lỗi OOM ngay, thay vì âm thầm dùng RAM hệ thống và chậm đi hàng chục lần.
