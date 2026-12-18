# Hướng dẫn nhóm — Đề tài 4: VAE · DCGAN · DDPM trên CelebA 64×64

| Thành viên | Phụ trách | Thư mục của bạn | Config |
|---|---|---|---|
| A | **VAE** | `gen/vae/` (`model.py`, `train.py`) | `configs/vae.toml` |
| B | **DCGAN** | `gen/dcgan/` (`model.py`, `train.py`) | `configs/dcgan.toml` |
| C (nhóm trưởng) | **DDPM** + phần dùng chung | `gen/ddpm/`, `gen/common/`, `gen/data/`, `gen/eval/` | `configs/ddpm.toml`, `configs/benchmark.toml` |

Luật chơi chung nằm trong `CLAUDE.md` (mục *The shared contract*, *Data rules*, *Benchmark rules*). Đọc một lần trước khi code.

---

## 1. Cài đặt (Windows, PowerShell)

```powershell
git clone <url-repo> ImageGen
cd ImageGen
git switch main
python -m venv .venv

# Bước 1 — PyTorch bản CUDA, CHỈ từ index của PyTorch (dùng --extra-index-url sẽ bị cài nhầm bản CPU)
.venv\Scripts\pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
# Bước 2 — phần còn lại
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt

# Kiểm tra: phải in ra "...+cu132 True"
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
`cu132` cần driver NVIDIA có `CUDA Version >= 13.2` trong `nvidia-smi`. Driver cũ hơn: hỏi nhóm trưởng để chọn cặp torch/torchvision phù hợp.

## 2. Dataset (CelebA)

Mọi người dùng **cùng một bản CelebA** và **cùng một cách tiền xử lý** (code sẵn trong `gen/data/celeba.py`, không ai tự sửa).

- Tự động (hay lỗi quota Google Drive): `python -c "from gen.data.celeba import get_celeba; get_celeba('train', download=True)"`
- Tải tay (khuyến nghị): lấy từ drive nhóm (`<link drive nhóm>`) rồi giải nén để có:
  ```
  data/celeba/img_align_celeba/000001.jpg ... 202599.jpg
  data/celeba/list_eval_partition.txt  list_attr_celeba.txt  identity_CelebA.txt
  data/celeba/list_bbox_celeba.txt     list_landmarks_align_celeba.txt
  ```
- Cách khác: repo đã có sẵn các CSV trong `gen/data/`, chỉ cần đặt ảnh vào `gen/data/img_align_celeba/`.
- `data/` và ảnh CelebA bị gitignore: **không commit dataset**.

## 3. Việc của bạn (A: VAE, B: DCGAN)

Code của bạn đang ở dạng **khung (stub)**: mỗi hàm có docstring 3 mục và một `return` giả.
1. Mở `gen/<model>/model.py` và `gen/<model>/train.py`, làm theo mục **"Hướng dẫn cài đặt"** của từng hàm.
2. Cài xong hàm nào thì **xóa mục "Hướng dẫn cài đặt:"** của hàm đó (giữ "Chức năng" và "Lưu ý kỹ thuật").
   Test của hàm đó sẽ tự bật lên; khi còn mục này test chỉ báo *skipped*.
3. Chỉ sửa trong thư mục của mình + `configs/<model>.toml` (mục `[model]`, `[train]`, và `batch_size`).
   Muốn đổi `gen/common`, `gen/data`, `gen/eval`, `gen/train.py` hay `[data]` → mở PR và báo nhóm trưởng.

**Hợp đồng bắt buộc** (bộ đánh giá chỉ gọi những hàm này):
- `sample(n, z=None, generator=None) -> Tensor[n, 3, 64, 64]`, float32, trong **[-1, 1]**, cùng `z` ⇒ cùng ảnh.
- `sample_latent(n, generator=None) -> Tensor[n, *latent_shape]`.
- `interpolate(z0, z1, steps)` — nhóm trưởng cài trong lớp cha `BaseGenerativeModel` (`gen/common`); bạn không phải viết,
  chỉ cần `sample(z=...)` đúng là nội suy chạy (VAE dùng linear, DCGAN dùng slerp — đã khai báo sẵn trong class).
- `build(cfg) -> (model, optimizers)` và `train_step(model, batch, optimizers, scaler, step, cfg) -> dict[str, float]`.

## 4. Chạy thử rồi train

```powershell
# Chạy thử nhanh trên 2.000 ảnh, 300 step (vài phút) — xem ảnh mẫu trong checkpoints/<model>/<run>/samples/
.venv\Scripts\python -m gen.train --config configs/vae.toml --max-samples 2000 --max-steps 300

# Train đầy đủ (cắm sạc, chế độ hiệu năng cao)
.venv\Scripts\python -m gen.train --config configs/vae.toml
```
Hết VRAM (`CUDA out of memory`): giảm `batch_size` trong config của bạn và ghi lại trong báo cáo.

## 5. Checklist trước khi nộp checkpoint

```powershell
.venv\Scripts\ruff check .
.venv\Scripts\python -m pytest tests/test_contract.py -k vae -v     # thay vae bằng dcgan
.venv\Scripts\python -m pytest                                      # cả bộ: không được có FAILED
```
- [ ] `tests/test_contract.py -k <model>`: **không còn SKIPPED, không FAILED**. Đặc biệt: shape `[n,3,64,64]`, giá trị trong [-1,1],
      cùng z ⇒ cùng ảnh, `train_step` cập nhật trọng số, checkpoint nạp lại cho cùng ảnh.
- [ ] Lưới ảnh mẫu cuối cùng trông hợp lý (không đen/xám đều, không 64 ảnh giống hệt nhau).
- [ ] Đường cong loss (`metrics.csv` / `metrics.png`) không có NaN.
- [ ] Tải checkpoint cuối lên drive nhóm: `<link drive nhóm>/checkpoints/<model>/<run>/step_XXXXXXX.pt`
      (**không commit lên git**; file `.pt` đã bị ignore).
- [ ] Train **đủ số epoch trong config** (VAE 20, DCGAN 20, DDPM 30), không dừng sớm cho bản nộp chính thức.
- [ ] Ghi vào PR: số epoch/step, **giờ GPU** và **VRAM đỉnh khi train** (cả hai tự lưu trong checkpoint), batch size,
      mọi thay đổi so với config mặc định.

## 6. Git

- Nhánh riêng: `feat/vae-<việc>` hoặc `feat/dcgan-<việc>`, tách từ `main`; mở PR vào `main`, nhóm trưởng review.
- Không commit: `data/`, `checkpoints/`, `outputs/`, file `.pt/.pth/.npz` (đã có trong `.gitignore`).
- Nhánh `app/sd-inference` là web app Stable Diffusion cũ, **không liên quan** tới phần chấm điểm; đừng merge vào `main`.

## 7. Benchmark (nhóm trưởng chạy, một máy, một lần cho cả 3)

```powershell
.venv\Scripts\python -m gen.eval.benchmark --reference-stats          # một lần: thống kê FID của tập test
.venv\Scripts\python -m gen.eval.benchmark --ckpt vae=... --ckpt dcgan=... --ckpt ddpm=...
.venv\Scripts\python -m gen.interpolate    --ckpt vae=... --ckpt dcgan=... --ckpt ddpm=...
```
Kết quả: `outputs/benchmark/results.{csv,md}` + lưới ảnh mẫu; `outputs/interpolation/<model>.png`.
Mọi thông số đo nằm trong `configs/benchmark.toml` (5.000 ảnh FID, batch 1 & 64, 2.000 cặp LPIPS từ 500 ảnh, seed 2026).
