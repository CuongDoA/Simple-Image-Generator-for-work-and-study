# Đề tài 4 — Mô hình sinh ảnh: VAE, DCGAN và DDPM

Ba mô hình sinh ảnh tự cài đặt bằng PyTorch, huấn luyện trên **cùng một tập CelebA 64×64**, so sánh bằng **FID**,
**tốc độ sinh ảnh** và **độ đa dạng (LPIPS)**. Phần mở rộng: nội suy không gian ẩn.

> Trạng thái: khung (skeleton) — các hàm có docstring hướng dẫn, chưa có logic.

- Cài đặt, dataset, phân công, checklist nộp bài: **[TEAM_GUIDE.md](TEAM_GUIDE.md)**
- Quy chuẩn kiến trúc và quy tắc benchmark công bằng: **[CLAUDE.md](CLAUDE.md)**
- Sơ đồ luồng huấn luyện và đánh giá: **[ARCHITECTURE.md](ARCHITECTURE.md)**

```powershell
python -m gen.train --config configs/vae.toml --max-samples 2000 --max-steps 300   # chạy thử
python -m gen.eval.benchmark --ckpt vae=... --ckpt dcgan=... --ckpt ddpm=...        # so sánh
python -m pytest                                                                    # kiểm tra contract
```
