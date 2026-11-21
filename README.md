---
title: Wan Motion Control Studio
emoji: 🎬
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
short_description: Wan2.1 VACE Motion Control Studio (ZeroGPU H200 + 16 vCPU)
---

# 🎬 Wan2.1 VACE Motion Control Studio

Studio điều khiển chuyển động nhân vật theo video mẫu (kiểu Animaker.dev) chạy trên kiến trúc Hybrid:
- **16 vCPU + 96.86 GiB RAM (0 giây GPU)**: Cắt video, chuẩn hóa 16 FPS, trích xuất khung xương/viền chuyển động (Motion Skeleton / Structural Edge / Grayscale / RGB) và ghép âm thanh gốc bằng `ffmpeg` + `OpenCV`.
- **Nvidia H200 70 GB VRAM (ZeroGPU) hoặc GPU Ngoài (Modal / RunPod)**: Chỉ chạy vòng lặp khuếch tán `Wan-AI/Wan2.1-VACE-1.3B-diffusers` (`torch.bfloat16`, `UniPCMultistepScheduler`).
