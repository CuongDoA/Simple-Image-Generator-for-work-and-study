# Đề tài 4 — Mô hình sinh ảnh: VAE, DCGAN và DDPM

Ba mô hình sinh ảnh tự cài đặt bằng PyTorch, huấn luyện trên **cùng một tập CelebA 64×64**, so sánh bằng **FID**,
**tốc độ sinh ảnh** và **độ đa dạng (LPIPS)**. Phần mở rộng: nội suy không gian ẩn.

> Trạng thái: cả 3 mô hình đã cài đặt, train đủ số epoch và đo xong FID / LPIPS / tốc độ (5.000 ảnh FID mỗi mô hình).

- Cài đặt, dataset, phân công, checklist nộp bài: **[TEAM_GUIDE.md](TEAM_GUIDE.md)**
- Quy chuẩn kiến trúc và quy tắc benchmark công bằng: **[CLAUDE.md](CLAUDE.md)**
- Sơ đồ luồng huấn luyện và đánh giá: **[ARCHITECTURE.md](ARCHITECTURE.md)**

```powershell
python -m gen.train --config configs/vae.toml --max-samples 2000 --max-steps 300   # chạy thử
python -X utf8 -m gen.eval.benchmark --ckpt vae=checkpoints/vae/vae-kaggle/step_0025420.pt --ckpt dcgan=checkpoints/dcgan/dcgan-kaggle/step_0025420.pt --ckpt ddpm=checkpoints/ddpm/ddpm-kaggle/step_0076290.pt   # so sánh
python -X utf8 -m gen.interpolate --ckpt vae=checkpoints/vae/vae-kaggle/step_0025420.pt --ckpt dcgan=checkpoints/dcgan/dcgan-kaggle/step_0025420.pt --ckpt ddpm=checkpoints/ddpm/ddpm-kaggle/step_0076290.pt   # nội suy
python -m pytest                                                                    # kiểm tra contract
```

Những thứ **không nằm trong Git**, lấy từ drive nhóm rồi đặt đúng chỗ (chạy lệnh từ thư mục gốc của repo):

| Cần có | Đặt ở |
|---|---|
| Ảnh CelebA | `gen/data/img_align_celeba/` (các CSV đi kèm đã có trong repo), hoặc bố cục chính thức trong `data/celeba/` |
| Checkpoint cuối | `checkpoints/vae/vae-kaggle/step_0025420.pt`, `checkpoints/dcgan/dcgan-kaggle/step_0025420.pt`, `checkpoints/ddpm/ddpm-kaggle/step_0076290.pt` |
| Thống kê FID | `data/fid_stats/celeba64_test.npz` (hoặc tự tính: `python -m gen.eval.benchmark --reference-stats`) |
