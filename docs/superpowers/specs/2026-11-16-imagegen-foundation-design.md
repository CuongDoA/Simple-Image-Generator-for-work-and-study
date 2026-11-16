# ImageGen — Thiết kế nền tảng

**Ngày:** 2026-11-16 · **Trạng thái:** khung đã dựng, chờ duyệt trước khi viết logic

## Mục đích
Ứng dụng tạo ảnh chạy 100% local trên một máy Windows 11 (RTX 4060 Laptop 8 GB VRAM).
Không gọi API bên ngoài lúc chạy. Một người dùng, truy cập qua trình duyệt tại `127.0.0.1`.

## Mục tiêu
- Text-to-Image, Image-to-Image
- Quản lý LoRA: quét thư mục, xem danh sách, áp dụng nhiều LoRA kèm trọng số
- Lịch sử tạo ảnh: tìm kiếm, xem lại thông số, tạo lại từ thông số cũ
- Hàng đợi job, tiến độ từng step + ảnh preview qua WebSocket, hủy job

## Không làm (ở giai đoạn này)
Flux/SD3, ControlNet, inpainting, upscaler, train LoRA, nhiều người dùng, đăng nhập, tải model từ trong app.

## Anti-goal
- Gặp OOM hoặc treo GPU với cấu hình mặc định trên 8 GB
- Âm thầm gọi mạng lúc chạy (kể cả HF Hub)
- UI đứng im không phản hồi trong lúc tạo ảnh

## Quyết định đã chốt (người dùng chọn)
| Vấn đề | Lựa chọn |
|---|---|
| Dòng model | SD1.5 + SDXL (gồm Pony/Illustrious, vì chúng dựa trên SDXL) |
| Nguồn weights | File `.safetensors` đơn lẻ, người dùng tự đặt vào `models/` |
| Lịch sử | SQLite + file PNG trong `outputs/YYYY-MM-DD/` |
| Luồng job | Hàng đợi + tiến độ realtime + preview qua WebSocket |
| Stack | Python, PyTorch, diffusers, FastAPI; frontend JS thuần (ES modules, không có bước build) |

## Các cách tiếp cận đã cân nhắc
1. **Một process, một GPU worker thread** (đã chọn): FastAPI (asyncio) nhận request, đẩy job vào hàng đợi; một thread duy nhất giữ pipeline và chạy diffusers; sự kiện được đẩy ngược về loop qua `call_soon_threadsafe`. Đơn giản, không cần IPC, phù hợp một GPU và một người dùng.
2. Tách worker ra process riêng (multiprocessing/Redis): cô lập crash tốt hơn, nhưng phải tốn IPC và serialize ảnh. Thừa với nhu cầu một người dùng.
3. Xử lý đồng bộ trong request handler: không làm được hàng đợi hay tiến độ realtime, nên loại.

## Kiến trúc (Claude tự quyết, người dùng có thể sửa)
- Các module: `api` (HTTP/WS) → `jobs` (hàng đợi, worker, event bus) → `engine` (diffusers). `registry` quét weights. `storage` lo SQLite và file output.
- Hướng phụ thuộc một chiều: `engine` không import FastAPI và không biết đến DB; `api` không gọi diffusers trực tiếp.
- Chính sách VRAM: mỗi lúc chỉ giữ một checkpoint. Bật fp16 + `enable_vae_slicing()`. SDXL dùng `enable_model_cpu_offload()`. SD1.5 nằm hẳn trên GPU, có thể bật offload qua config. Bật VAE tiling khi cạnh ảnh > 1024. Img2img dùng chung component với txt2img qua `from_pipe` nên không tốn thêm VRAM.
- **Chạy offline với single-file:** mặc định `from_single_file` sẽ tải config/tokenizer từ HF Hub. Vì vậy `models/configs/{sd15,sdxl}/` chứa sẵn config diffusers. Script `scripts/fetch_configs.py` chạy một lần lúc cài đặt (lần duy nhất có mạng); khi chạy app thì luôn đặt `HF_HUB_OFFLINE=1` và truyền `config=`, `local_files_only=True`.
- VAE của SDXL bị NaN ở fp16, nên dùng file `sdxl-vae-fp16-fix` đặt trong `models/vae/`. Nếu thiếu file này thì upcast VAE lên fp32.
- Preview: mặc định chiếu latent sang RGB bằng phép biến đổi tuyến tính (không cần model thêm). TAESD là tùy chọn.
- LoRA: dùng adapter của diffusers/peft (`load_lora_weights(adapter_name=…)`, `set_adapters`). Kiểm tra LoRA cùng dòng model với checkpoint trước khi áp dụng.

## Để lại cho người viết code
Schema DB chi tiết, các endpoint cụ thể, bố cục UI. Mỗi phần có plan riêng (xem roadmap trong plan scaffold).
