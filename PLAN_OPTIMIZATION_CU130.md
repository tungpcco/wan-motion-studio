# Phương Án Cải Tiến Hiệu Năng & Tối Ưu Chi Phí (`CUDA 13.0` + `SageAttention` + `32GB VRAM Cache` + `Custom Docker Image`)

> **Trạng thái:** Chờ người dùng kiểm tra & phê duyệt trước khi chỉnh sửa mã nguồn và cập nhật RunPod Template.
> **Tỷ giá quy đổi áp dụng:** **`$1 USD = 27.100 VNĐ`**

---

## 1. Dữ liệu Đo Thực Tế Trước Cải Tiến (Pod `4znutua7jnux2t` — `RTX 5090 32 GB`)

Dữ liệu trích xuất trực tiếp từ file log thực thi trên Pod `4znutua7jnux2t` (bài test chạy **9:16 thường `512x896`** $\rightarrow$ Lanczos Upscale `720x1280 HD`, video 5s = `129 frames`, `8 steps`) và đối soát số dư RunPod API:

### 1.1. Bảng bóc tách thời gian thực tế (`512x896`, `Tổng xử lý video: 380.0s` + `40s khởi động Pod`)

| Giai đoạn | Thông số ghi nhận từ Log | Thời gian | Tỷ lệ trong `380s` |
| :--- | :--- | :---: | :---: |
| **0. Khởi động Pod** | Tải & cài lại các `.whl` từ `/workspace/.cache/pip` vào container mới | **`40.0s`** *(ngoài 380s)* | — |
| **1. Stage 1** | `SAM 3.1 VideoTrack` (`129/129` frames @ `22.64 it/s` = `5.7s`) + `CLIP Vision H` + `UMT5-XXL` + Stage 2 `WanSCAILToVideo` | **`~21.0s`** | 5.5% |
| **2. Nạp UNET + Pre-bake LoRA** | Load `wan2.1_14B_SCAIL_2_fp8_scaled` + **`Pre-baked 1261 LoRA layers in 58.3s!`** | **`~70.0s`** | 18.4% |
| **3. KSampler (Diffusion)** | `8/8 [04:02<00:00, 30.30s/it]`, `frames=129`, `context_window=81/29`, `cfg=1.0` | **`242.4s`** | 63.8% |
| **4. VAEDecodeTiled + FFmpeg** | `VAEDecodeTiled [768, 64, 4096, 4]` + Lanczos Upscale `720x1280` + `libx264` + Mux Audio | **`~46.6s`** | 12.3% |
| **Tổng thời gian 1 video 5s (`512x896`)** | Báo trên UI: **`380.0s`** (tổng cả khởi động Pod: **`~420s`**) | **`380.0s`** | **100%** |

> **Tại sao `512x896` trên RTX 5090 lại mất tới `30.30s/it`?**
> Do chạy dưới nền cũ đang dính đồng thời **3 đòn giảm tốc**: (1) PyTorch `cu128` làm ComfyUI báo mất kernel CUDA 13.0 tối ưu cho Blackwell, (2) bị tắt `allow_fp16_accumulation = False` do nhận nhầm ngưỡng `< 36 GB`, và (3) chưa cài `SageAttention`. Nếu chạy thẳng **Native `704x1248 HD`** trên cấu hình cũ này, số token chuỗi tăng gần gấp đôi (`77.056` $\rightarrow$ `147.576`), thời gian sẽ đội lên **~13–15 phút/video**.

### 1.2. Chi phí thực tế theo tỷ giá `$1 = 27.100 VNĐ`

* **Số dư trước bật Pod `4znutua7jnux2t`:** `$12.4433`
* **Số dư sau khi Terminate `4znutua7jnux2t`:** `$11.9113`
* **Tổng chi phí thực tế cho cả phiên thử nghiệm (~23 phút bật Pod cài đặt, test Cloudflare, sửa chọn nhầm backend, render 380s & đọc log):**
  `0.5320 USD` = **`14.417 VNĐ`**
* **Chi phí GPU thuần cho 1 video `380.0s` trên RTX 5090 (`$1.39/hr` = `37.669 VNĐ/giờ`):**
  $$\frac{380}{3600} \times \$1.39 = \mathbf{\$0.1467\text{ USD}} \approx \mathbf{3.976\text{ VNĐ / video}}$$

---

## 2. Chi Tiết Kỹ Thuật 4 Hạng Mục Cải Tiến

### Cải tiến 1: Nâng cấp Base Image lên `CUDA 13.0 + PyTorch 2.9.1` & Kích hoạt `SageAttention`

* **Vấn đề hiện tại trong log:**
  * Base image `cu1281` bị ComfyUI / `comfy-kitchen` cảnh báo:
    `WARNING: You need pytorch with cu130 or higher to use optimized CUDA operations.`
  * Chưa cài đặt `sageattention`, khiến khối lượng Self-Attention chuỗi dài (`context_length = 81`) ở bước `KSampler` mất `30.30s / step` (`242.4s` cho 8 steps).
* **Phương án kỹ thuật:**
  1. Chuyển Base Image sang image chính chủ mới nhất của RunPod: **`runpod/pytorch:2.2.0-cu1300-torch291-ubuntu2404`** (PyTorch `2.9.1`, CUDA `13.0.0`, Ubuntu `24.04`, dung lượng gốc chỉ `9.05 GB` — nhẹ hơn cả bản `cu1281`).
  2. Cài đặt **`sageattention`** vào image để tối ưu phép tính Attention (`QK^T V`) bằng nhân Triton / FP8 trên cả kiến trúc **Blackwell (`sm_120`: RTX 5090, RTX PRO 4500)** lẫn **Ada (`sm_89`: RTX 4090, L40S)**.
  3. Trong [scail2_engine.py](file:///d:/PROJECT/wan-motion-studio/scail2_engine.py) (`run_stage2_context_window_scail2_on_gpu`): kiểm tra an toàn `importlib.util.find_spec("sageattention")`; nếu có và `torch.cuda.is_available()`, tự động bật cờ `comfy.cli_args.args.use_sage_attention = True` (kèm fallback về SDPA nếu môi trường không có).
* **Kỳ vọng:** Giảm **30% – 45%** thời gian `KSampler` (từ `242.4s` xuống còn **`~135 – 165s`**).

---

### Cải tiến 2: Tối ưu Quản Lý VRAM & Cache Cho GPU `32 GB` (`RTX 5090`, `RTX PRO 4500 Blackwell`)

* **Vấn đề hiện tại trong [scail2_engine.py](file:///d:/PROJECT/wan-motion-studio/scail2_engine.py):**
  * Ngưỡng `is_low_vram_gpu` tại [dòng 543](file:///d:/PROJECT/wan-motion-studio/scail2_engine.py#L543) đang đặt `vram_gb < 36.0`, khiến các card **32 GB (`31.36 – 31.84 GB`)** bị phân loại nhầm thành card VRAM thấp:
    1. Bị tắt **`allow_fp16_accumulation = False`** tại [dòng 608](file:///d:/PROJECT/wan-motion-studio/scail2_engine.py#L608) $\rightarrow$ giảm tốc độ nhân ma trận Tensor Core.
    2. Bị ép chạy vòng lặp Python gộp `1261` lớp LoRA (**`Pre-baked LoRAs in 58.3s!`**) ở mỗi lần nạp model.
    3. Bị xóa sạch `unet` khỏi `_WORKER_CACHE` sau khi `KSampler` chạy xong tại [dòng 1096–1099](file:///d:/PROJECT/wan-motion-studio/scail2_engine.py#L1096-L1099) $\rightarrow$ **video thứ 2 trở đi vẫn phải nạp & pre-bake lại mất ~70s!**
* **Phương án kỹ thuật (Tách rõ 4 tầng VRAM theo phần cứng thực tế):**
  * **Tầng 1 — `< 20 GB` (`T4 16 GB`):** `is_ultra_low_vram_gpu = True` (giữ context `33/9`, pre-bake LoRA, xả toàn bộ cache).
  * **Tầng 2 — `20 GB – 26.5 GB` (`RTX 4090 / L4 24 GB`):** `is_24gb_class_gpu = True` (context `61/21` cho HD, pre-bake LoRA, xả VAE + UNET để không bao giờ tràn 24 GB).
  * **Tầng 3 — `28 GB – 40 GB` (`RTX 5090 32 GB`, `RTX PRO 4500 32 GB`):** `is_32gb_class_gpu = True`:
    * Giữ nguyên `context_length = 81, context_overlap = 29`.
    * Bật **`allow_fp16_accumulation = True`** (tăng tốc tính toán trên Blackwell).
    * **Không chạy vòng lặp Pre-bake `58.3s`**: để ComfyUI nạp trực tiếp `wan2.1_14B_SCAIL_2_fp8_scaled` + 2 LoRA (`~14.3 GB` VRAM, mất khoảng 3–5s).
    * **Giữ `unet` trong `_WORKER_CACHE`** xuyên suốt phiên làm việc của Pod (video thứ 2 trở đi tốn **`0s` nạp lại UNET**!).
    * Vẫn giữ xả `vae` trước `KSampler` và dùng `VAEDecodeTiled` `tile_size = 512` khi độ phân giải `>= 1024px` (vì khi đã xả UNET trước lúc decode hoặc ở bước peak activation, `512` giúp 32 GB luôn dư > 8 GB VRAM an toàn 100%).
  * **Tầng 4 — `>= 40 GB` (`L40S 48 GB`, `A100 80 GB`, `H200`):** Giữ cả `vae` lẫn `unet` trong `_WORKER_CACHE`, `tile_size = 768`.
* **Kỳ vọng:** Tiết kiệm **`~55 – 60s`** ngay ở video đầu tiên, và **`~70s`** ở mỗi video tiếp theo trên cùng 1 Pod.

---

### Cải tiến 3: Đóng Gói Custom Docker Image (`ghcr.io/tungpcco/wan-motion-studio:pod-cu130`) Cài Sẵn Toàn Bộ Thư Viện

* **Vấn đề hiện tại:** Mỗi lần bật Pod mới, `start_pod.sh` tốn **`~40 giây`** để `pip install` lại toàn bộ gói từ `/workspace/.cache/pip` vào container mới.
* **Phương án kỹ thuật:**
  1. Tạo file **`Dockerfile.pod`** kế thừa từ `runpod/pytorch:2.2.0-cu1300-torch291-ubuntu2404`:
     * Cài sẵn `ffmpeg`, `git`, `libgl1`, `libglib2.0-0`, `ca-certificates`.
     * Cài sẵn toàn bộ gói trong `requirements.txt` (trừ `runpod` để tránh xung đột `cryptography` Debian), `gradio>=5.29.0,<6.0.0`, và `sageattention`.
     * Tải sẵn binary `/usr/local/bin/cloudflared` vào image.
     * Copy sẵn mã nguồn vào `/opt/wan-motion-studio`.
  2. Cập nhật **`.github/workflows/docker-publish.yml`**:
     * Thêm bước dọn sạch dung lượng dư thừa trên GitHub Actions runner (`rm -rf /usr/share/dotnet /opt/ghc ...`) để đủ chỗ build image base `9.05 GB`.
     * Build và push 2 tag song song:
       * `:latest` (từ `Dockerfile` cho RunPod Serverless).
       * `:pod-cu130` (từ `Dockerfile.pod` cho Dedicated Pod).
  3. Cập nhật **`start_pod.sh`** & **RunPod Pod Template `9gzgv3sf75`**:
     * Template `9gzgv3sf75` trỏ sang `ghcr.io/tungpcco/wan-motion-studio:pod-cu130`.
     * Khi Pod bật lên: chỉ `git pull` code mới nhất (< 1s), bật `cloudflared` + `app.py` ngay mà **không cần `pip install` lại** (`if ! python3 -c "import diffusers, gradio, sageattention" ...`).
* **Kỳ vọng:** Thời gian khởi động từ lúc bấm Deploy đến lúc mở được link Web giảm từ **`40s`** xuống **`~8 – 12s`**.

---

### Cải tiến 4: Sửa Nhãn UI & Đo Thời Gian Chi Tiết Trong `app.py`

* **Vấn đề hiện tại:** Khi chạy trên Pod RunPod, lựa chọn đầu tiên trong [app.py](file:///d:/PROJECT/wan-motion-studio/app.py#L74) vẫn ghi nhãn `⚡ ZeroGPU Nvidia H200 70GB (Miễn phí tích hợp sẵn trên Hugging Face Space)` và dòng `backend_used` tại [dòng 1048](file:///d:/PROJECT/wan-motion-studio/app.py#L1048) in cứng `Nvidia H200 (70 GB VRAM - ZeroGPU)`, dễ làm bạn bấm nhầm sang `RunPod Serverless GPU`.
* **Phương án kỹ thuật:**
  1. Tự động kiểm tra `os.environ.get("SPACE_ID")`:
     * Nếu **không phải HF Space** và máy có CUDA (`torch.cuda.is_available()`): hiển thị nhãn động theo card thật, ví dụ:
       `⚡ GPU Trực Tiếp Trên Pod (NVIDIA GeForce RTX 5090 — 32.0 GB VRAM)`
     * Và `backend_used` báo đúng tên card thật (`torch.cuda.get_device_name(0)`).
  2. Trong `status_box` trả về sau khi render xong: tách thêm thời gian **Stage 1 / Stage 2** và trạng thái `SageAttention` đang bật hay tắt để bạn dễ đối chiếu hiệu năng.

---

## 3. Bảng Dự Toán Hiệu Năng & Chi Phí Sau Cải Tiến (`$1 = 27.100 VNĐ`)

*(Áp dụng cho video mẫu **5 giây = 129 frames**, `8 steps`, `CFG 1.0`, `pose_strength 0.8`. Lưu ý: Native `704x1248` có số token gần gấp đôi `512x896` — `147.576` vs `77.056` — nên độ phức tạp Attention $O(L^2)$ nặng hơn ~3x)*

### A. So sánh trên `NVIDIA GeForce RTX 5090 (32 GB)` — **`$1.39/hr` (`37.669 VNĐ/giờ`)**

| Kịch bản | Trước cải tiến | Sau cải tiến (Video #1) | Sau cải tiến (Video #2+ cùng Pod) |
| :--- | :---: | :---: | :---: |
| **Thời gian khởi động Pod** | `40s` *(đo thực tế)* | **`~10s`** | `0s` |
| **9:16 thường `512x896` $\rightarrow$ Upscale `720x1280 HD`** | `380.0s` *(đo thực tế)* | **`~130 – 160s`** | **`~115 – 145s`** |
| **Chi phí GPU / 1 video (`512x896 -> HD`)** | `3.976 VNĐ` (`$0.1467`) | **`~1.360 – 1.675 VNĐ`** (`~$0.050 – $0.062`) | **`~1.200 – 1.520 VNĐ`** (`~$0.044 – $0.056`) |
| **Native 9:16 HD `704x1248` $\rightarrow$ `720x1280 HD`** | `~800 – 900s` *(ước tính cũ)* | **`~305 – 375s` (~5–6 phút)** | **`~290 – 360s`** |
| **Chi phí GPU / 1 video (`Native 704x1248`)** | `~8.400 – 9.400 VNĐ` | **`~3.200 – 3.925 VNĐ`** (`~$0.118 – $0.145`) | **`~3.035 – 3.765 VNĐ`** (`~$0.112 – $0.139`) |

### B. So sánh với `NVIDIA RTX PRO 4500 Blackwell (32 GB)` — **`$0.72/hr` (`19.512 VNĐ/giờ`)**

| Kịch bản | Thời gian dự kiến sau cải tiến | Chi phí GPU / 1 video (`1$ = 27.100đ`) |
| :--- | :---: | :---: |
| **Video 5s (`512x896` $\rightarrow$ `720x1280 HD`)** | **`~165 – 205s`** | **`~895 – 1.110 VNĐ / video`** (`~$0.033 – $0.041`) |
| **Video 5s (Native `704x1248 HD`)** | **`~390 – 480s`** | **`~2.115 – 2.600 VNĐ / video`** (`~$0.078 – $0.096`) |

*(Với số dư hiện tại **`$11.9113` (~322.800 VNĐ)**, sau gói cải tiến này bạn có thể render được khoảng **85 – 240 video** trên RTX 5090 hoặc **120 – 320 video** trên RTX PRO 4500 Blackwell tùy chọn chế độ `512x896 -> HD` hay `Native 704x1248`!)*

---

## 4. Danh Sách File Tác Động & Kế Hoạch Kiểm Thử

| File / Tài nguyên | Hành động | Nội dung thay đổi chính |
| :--- | :---: | :--- |
| `Dockerfile.pod` | `CREATE` | Base `runpod/pytorch:2.2.0-cu1300-torch291-ubuntu2404`, cài sẵn `ffmpeg`, `requirements.txt` (không `runpod`), `gradio 5.x`, `sageattention`, `cloudflared` |
| `.github/workflows/docker-publish.yml` | `MODIFY` | Dọn đĩa GitHub Actions runner & build song song `:latest` + `:pod-cu130` trên `ghcr.io` |
| `scail2_engine.py` | `MODIFY` | Tách tầng VRAM 32 GB (`>= 28 GB`), bật `allow_fp16_accumulation`, bỏ pre-bake `58.3s` trên `>= 28 GB`, giữ `unet` trong `_WORKER_CACHE`, bật `SageAttention` an toàn |
| `app.py` | `MODIFY` | Nhãn backend & tên GPU động theo phần cứng thật trên Pod, hiển thị thêm trạng thái `SageAttention` |
| `start_pod.sh` | `MODIFY` | Kiểm tra nhanh nếu thư viện đã cài sẵn trong Docker Image thì bỏ qua `pip install`, tự bật `cloudflared` + `app.py` |
| RunPod Template `9gzgv3sf75` | `MODIFY` | Cập nhật `imageName` sang `ghcr.io/tungpcco/wan-motion-studio:pod-cu130` (chỉ thực hiện sau khi GitHub Actions build `:pod-cu130` thành công 100%) |

### Quy trình Kiểm thử sau khi bạn duyệt
1. Chạy `python -m py_compile app.py scail2_engine.py runpod_handler.py modal_worker.py` và smoke test cục bộ.
2. Push lên GitHub và theo dõi GitHub Actions build thành công `ghcr.io/tungpcco/wan-motion-studio:pod-cu130`.
3. Cập nhật RunPod Template `9gzgv3sf75`.
4. (Khi bạn yêu cầu bật Pod) Chạy test lại đúng 1 video 5s trên `RTX 5090` để đo log mới, đối chiếu thời gian & chi phí thực tế so với mốc `380.0s` ban đầu.

---

👉 **Nếu bạn đồng ý với toàn bộ phương án trên, chỉ cần nhắn `"Phê duyệt phương án"` để mình tiến hành triển khai ngay (hoàn toàn không tốn tiền RunPod trong lúc build trên GitHub)!**
