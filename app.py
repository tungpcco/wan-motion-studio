import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

try:
    import spaces  # MUST be imported before torch for ZeroGPU
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(*args, **kwargs):
            def _decorator(fn):
                return fn
            return _decorator

    spaces = _DummySpaces()

import torch
import datetime
import io
import json
import math
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import gradio as gr
import modal
import numpy as np
import PIL.Image

import base64
import urllib.error
import urllib.request
import modal_worker
from scail2_engine import (
    decode_mp4_bytes_to_frames_uint8,
    encode_frames_uint8_to_mp4_bytes,
    encode_scail2_video_on_cpu,
    interpolate_frames_2x,
    is_sage_attention_active,
    match_video_color_to_reference,
    prepare_scail2_inputs_on_cpu,
    run_scail2_comfy_pipeline_on_gpu,
    run_stage1_sam3_and_text_on_gpu,
    run_stage2_context_window_scail2_on_gpu,
    setup_scail2_on_cpu,
)

# ==============================================================================
# 1. BACKGROUND PRE-DOWNLOAD OF SCAIL-2 14B + SAM 3.1 ON 16-vCPU (0 GPU QUOTA)
# ==============================================================================
PRESETS_DIR = Path(__file__).resolve().parent / "presets"
MODAL_CONFIG_PATH = Path(tempfile.gettempdir()) / "wan_modal_credentials.json"
LOCAL_BUDGET_LEDGER_PATH = Path(tempfile.gettempdir()) / "wan_modal_budget_ledger.json"

RESOLUTION_PRESETS = {
    "9:16 Dọc Chuẩn Animaker.dev (512x896 - Node 287/288 default)": (512, 896),
    "9:16 Dọc HD Nhanh (608x1088)": (608, 1088),
    "16:9 Ngang Chuẩn Animaker.dev (896x512)": (896, 512),
    "1:1 Vuông (640x640)": (640, 640),
    "9:16 Dọc HD (704x1248)": (704, 1248),
    "16:9 Ngang HD (1248x704)": (1248, 704),
}

ANIMAKER_MODES = {
    "motion_transfer": "Motion Transfer (迁移 - Node 271 = false: Nhân vật Ảnh gốc chuyển động theo Video mẫu, giữ nền Ảnh gốc)",
    "character_replace": "Character Replace (替换 - Node 271 = true: Thay nhân vật trong Video mẫu bằng Ảnh gốc, giữ nền Video mẫu)",
}

MODAL_GPU_CHOICES = {
    "L40S (48 GB VRAM - ~$0.032/phút - Khuyên dùng cho SCAIL-2 14B)": "L40S",
    "A100-80GB (80 GB VRAM - ~$0.041/phút)": "A100-80GB",
    "H100 (80 GB VRAM - ~$0.065/phút - Tốc độ tối đa)": "H100",
    "A10G (24 GB VRAM - ~$0.018/phút - Cho clip ngắn)": "A10G",
}

def _resolve_local_backend_label() -> Tuple[str, str]:
    if os.environ.get("SPACE_ID"):
        return (
            "⚡ ZeroGPU Nvidia H200 70GB (Miễn phí tích hợp sẵn trên Hugging Face Space)",
            "Nvidia H200 (70 GB VRAM - ZeroGPU)",
        )
    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            return (
                f"⚡ GPU Trực Tiếp Trên Pod ({gpu_name} — {vram_gb:.1f} GB VRAM)",
                f"{gpu_name} ({vram_gb:.1f} GB VRAM - Local Pod)",
            )
        except Exception:
            pass
    return (
        "⚡ GPU Cục Bộ (Chưa phát hiện CUDA)",
        "Local CPU/GPU",
    )


BACKEND_ZEROGPU, LOCAL_GPU_DISPLAY_NAME = _resolve_local_backend_label()
BACKEND_RUNPOD = "🚀 RunPod Serverless GPU (L40S 48GB / RTX 4090 / H100 — Khuyên dùng cho 9:16 HD)"
BACKEND_TUNNEL = "🔥 Remote Dual-GPU Worker (2x T4 32GB VRAM / L4 Endpoint)"
BACKEND_MODAL = "☁️ Modal.com Serverless GPU (Tặng $30/tháng - Có Khóa Tự Ngắt ở $28.00)"

_LAST_LOCAL_TIMINGS: Dict[str, float] = {}

TUNNEL_CONFIG_PATH = Path(tempfile.gettempdir()) / "wan_remote_worker.json"
RUNPOD_CONFIG_PATH = Path(tempfile.gettempdir()) / "wan_runpod_credentials.json"


def load_saved_tunnel_url() -> str:
    env_url = os.environ.get("REMOTE_WORKER_URL", "").strip()
    if env_url:
        return env_url
    if TUNNEL_CONFIG_PATH.exists():
        try:
            u = json.loads(TUNNEL_CONFIG_PATH.read_text(encoding="utf-8")).get("url", "").strip()
            if u:
                return u
        except Exception:
            pass
    return ""


def save_tunnel_url(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if u.startswith("https://") or u.startswith("http://"):
        TUNNEL_CONFIG_PATH.write_text(
            json.dumps({"url": u, "updated_at": time.time()}),
            encoding="utf-8",
        )
    return u


def is_kaggle_tunnel_alive(url: str) -> bool:
    u = (url or "").strip().rstrip("/")
    if not u:
        return False
    try:
        with urllib.request.urlopen(f"{u}/health", timeout=6) as r:
            data = json.loads(r.read().decode("utf-8"))
            return bool(data.get("ok"))
    except Exception:
        return False


def auto_start_kaggle_gpu_worker(current_url: str = "") -> Tuple[str, str]:
    u = (current_url or "").strip().rstrip("/") or load_saved_tunnel_url()
    if is_kaggle_tunnel_alive(u):
        return u, f"🟢 Remote Dual-GPU Worker đang hoạt động tại: {u}"
    raise gr.Error("Vui lòng nhập địa chỉ Remote GPU Worker Endpoint đang hoạt động hoặc chọn ZeroGPU H200 / Modal.com!")


def auto_stop_kaggle_gpu_worker(tunnel_url: str = "") -> str:
    u = (tunnel_url or "").strip().rstrip("/") or load_saved_tunnel_url()
    if not u or not is_kaggle_tunnel_alive(u):
        return "🛑 Remote GPU Worker hiện đã TẮT (0 giây quota tiêu tốn)."
    try:
        req = urllib.request.Request(f"{u}/shutdown", data=b"{}", method="POST")
        urllib.request.urlopen(req, timeout=8).read()
    except Exception:
        pass
    return f"🛑 Đã gửi lệnh TẮT Remote GPU Worker ({u}) thành công!"

# Pre-download all 7 official SCAIL-2 14B + SAM 3.1 models in background on HF Spaces
if os.environ.get("SPACE_ID") or os.environ.get("SCAIL2_PREFETCH_ON_STARTUP") == "1":
    threading.Thread(target=setup_scail2_on_cpu, daemon=True).start()


# ==============================================================================
# 2. MODAL.COM CREDENTIALS & $28.00 HARD BUDGET CAP
# ==============================================================================
def _current_month_key() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m")


def read_local_budget_ledger() -> Dict[str, Any]:
    month_key = _current_month_key()
    if LOCAL_BUDGET_LEDGER_PATH.exists():
        try:
            data = json.loads(LOCAL_BUDGET_LEDGER_PATH.read_text(encoding="utf-8"))
            if data.get("month") == month_key:
                return data
        except Exception:
            pass
    return {"month": month_key, "spent_usd": 0.0, "runs": 0}


def write_local_budget_ledger(spent_usd: float, runs: int) -> Dict[str, Any]:
    data = {
        "month": _current_month_key(),
        "spent_usd": round(float(spent_usd), 5),
        "runs": int(runs),
    }
    LOCAL_BUDGET_LEDGER_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def format_budget_badge(budget_cap_usd: float = 28.0, manual_offset_usd: float = 0.0) -> str:
    ledger = read_local_budget_ledger()
    spent = float(ledger.get("spent_usd", 0.0)) + max(0.0, float(manual_offset_usd))
    cap = min(29.5, max(1.0, float(budget_cap_usd)))
    rem = max(0.0, cap - spent)
    runs = int(ledger.get("runs", 0))
    state_icon = "🟢 ĐANG BẢO VỆ AN TOÀN" if rem > 0.05 else "🛑 ĐÃ TỰ ĐỘNG KHÓA MODAL"
    return (
        f"{state_icon} | Tháng {ledger['month']}: Đã dùng ${spent:.4f} / ${cap:.2f} "
        f"(Còn lại ${rem:.4f} trước khi tự ngắt | Chừa ${30.0 - cap:.2f} dự phòng dưới mốc $30 | {runs} video)"
    )


def load_saved_modal_creds() -> Tuple[str, str]:
    tid = os.environ.get("MODAL_TOKEN_ID", "").strip()
    tsec = os.environ.get("MODAL_TOKEN_SECRET", "").strip()
    if tid and tsec:
        return tid, tsec
    if MODAL_CONFIG_PATH.exists():
        try:
            data = json.loads(MODAL_CONFIG_PATH.read_text(encoding="utf-8"))
            return data.get("token_id", "").strip(), data.get("token_secret", "").strip()
        except Exception:
            pass
    return "", ""


def save_modal_creds(token_id: str, token_secret: str) -> None:
    tid = (token_id or "").strip()
    tsec = (token_secret or "").strip()
    if tid and tsec:
        os.environ["MODAL_TOKEN_ID"] = tid
        os.environ["MODAL_TOKEN_SECRET"] = tsec
        MODAL_CONFIG_PATH.write_text(
            json.dumps({"token_id": tid, "token_secret": tsec}),
            encoding="utf-8",
        )


def resolve_modal_client(token_id: str, token_secret: str) -> modal.Client:
    tid = (token_id or "").strip()
    tsec = (token_secret or "").strip()
    if not (tid and tsec):
        saved_id, saved_sec = load_saved_modal_creds()
        tid = tid or saved_id
        tsec = tsec or saved_sec
    if not (tid and tsec):
        raise gr.Error(
            "Bạn chưa nhập Modal Token ID (ak-...) và Modal Token Secret (as-...). "
            "Hãy vào https://modal.com/settings/tokens tạo Token rồi dán vào ô bên dưới!"
        )
    save_modal_creds(tid, tsec)
    return modal.Client.from_credentials(tid, tsec)


def deploy_modal_worker_one_click(
    token_id: str,
    token_secret: str,
    modal_gpu_label: str,
    budget_cap_usd: float,
    manual_offset_usd: float,
) -> Tuple[str, str]:
    t0 = time.time()
    client = resolve_modal_client(token_id, token_secret)
    gpu_code = MODAL_GPU_CHOICES.get(modal_gpu_label, "L40S")
    badge = format_budget_badge(budget_cap_usd, manual_offset_usd)
    try:
        modal_worker.app.deploy(client=client)
    except Exception as e:
        err_str = str(e)
        if "payment method" in err_str.lower():
            msg = (
                "⚠️ Tài khoản Modal của bạn đã kết nối Token thành công, "
                "nhưng cần gắn thẻ xác minh tại https://modal.com/settings/billing để Modal mở khóa GPU ($30/tháng Free).\n"
                "🛡️ Khóa bảo vệ thẻ ở ngưỡng $" + f"{float(budget_cap_usd):.2f}/tháng đã được bật sẵn sàng!"
            )
            return msg, badge
        raise gr.Error(f"Lỗi khi Deploy lên Modal.com: {e}")

    elapsed = time.time() - t0
    msg = (
        f"✅ Đã kết nối & Deploy thành công Worker `{modal_worker.APP_NAME}` (SCAIL-2 14B + SAM 3.1) lên Modal.com sau {elapsed:.1f}s!\n"
        f"• Chế độ GPU Modal: {gpu_code} (Tự tắt container sau 15 giây nghỉ)\n"
        f"• 🛡️ Khóa tự ngắt bảo vệ thẻ: Tự động khóa cứng ở ${float(budget_cap_usd):.2f}/tháng\n"
        f"👉 Bây giờ bạn chỉ cần bấm '🚀 Tạo Video SCAIL-2'!"
    )
    return msg, badge


# ==============================================================================
# 3. ZEROGPU H200 70GB RUNNER (@spaces.GPU) FOR SCAIL-2 14B + SAM 3.1
# ==============================================================================
def compute_scail2_gpu_duration(
    ref_image_np: np.ndarray,
    pose_video_np: np.ndarray,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    num_frames: int,
    replace_mode: bool,
    sam3_video_prompt: str,
    sam3_image_prompt: str,
    sam3_max_objects: int,
    pose_strength: float,
    turbo_mode: bool,
    steps: int,
    cfg: float,
    flow_shift: float,
    distill_lora_strength: float,
    dpo_lora_strength: float,
    seed: int,
) -> int:
    chunks = max(1, math.ceil(max(1, num_frames - 5) / 76.0))
    step_factor = max(1.0, steps / 6.0)
    est = int(round(65 * chunks * step_factor)) + 25
    return max(90, min(240, est))


@spaces.GPU(duration=60)
def run_scail2_stage1_zerogpu(
    ref_image_np: np.ndarray,
    pose_video_np: np.ndarray,
    prompt: str,
    negative_prompt: str,
    replace_mode: bool,
    sam3_video_prompt: str,
    sam3_image_prompt: str,
    sam3_max_objects: int,
) -> Dict[str, Any]:
    return run_stage1_sam3_and_text_on_gpu(
        ref_image_np=ref_image_np,
        pose_video_np=pose_video_np,
        prompt=prompt,
        negative_prompt=negative_prompt,
        replace_mode=replace_mode,
        sam3_video_prompt=sam3_video_prompt,
        sam3_image_prompt=sam3_image_prompt,
        sam3_max_objects=sam3_max_objects,
    )


@spaces.GPU(duration=300)
def run_scail2_stage2_zerogpu(
    ref_image_np: np.ndarray,
    pose_video_np: np.ndarray,
    stage1_data: Dict[str, Any],
    width: int,
    height: int,
    num_frames: int,
    replace_mode: bool,
    pose_strength: float,
    turbo_mode: bool,
    steps: int,
    cfg: float,
    flow_shift: float,
    distill_lora_strength: float,
    dpo_lora_strength: float,
    seed: int,
    lazycache_threshold: float = 0.0,
) -> np.ndarray:
    return run_stage2_context_window_scail2_on_gpu(
        ref_image_np=ref_image_np,
        pose_video_np=pose_video_np,
        stage1_data=stage1_data,
        width=width,
        height=height,
        num_frames=num_frames,
        replace_mode=replace_mode,
        pose_strength=pose_strength,
        turbo_mode=turbo_mode,
        steps=steps,
        cfg=cfg,
        flow_shift=flow_shift,
        distill_lora_strength=distill_lora_strength,
        dpo_lora_strength=dpo_lora_strength,
        seed=seed,
        lazycache_threshold=lazycache_threshold,
    )


def run_scail2_on_h200_zerogpu(
    ref_image_np: np.ndarray,
    pose_video_np: np.ndarray,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    num_frames: int,
    replace_mode: bool,
    sam3_video_prompt: str,
    sam3_image_prompt: str,
    sam3_max_objects: int,
    pose_strength: float,
    turbo_mode: bool,
    steps: int,
    cfg: float,
    flow_shift: float,
    distill_lora_strength: float,
    dpo_lora_strength: float,
    seed: int,
    lazycache_threshold: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    t_s1 = time.time()
    stage1 = run_scail2_stage1_zerogpu(
        ref_image_np=ref_image_np,
        pose_video_np=pose_video_np,
        prompt=prompt,
        negative_prompt=negative_prompt,
        replace_mode=replace_mode,
        sam3_video_prompt=sam3_video_prompt,
        sam3_image_prompt=sam3_image_prompt,
        sam3_max_objects=sam3_max_objects,
    )
    _LAST_LOCAL_TIMINGS["stage1_sec"] = time.time() - t_s1
    t_s2 = time.time()
    out_uint8 = run_scail2_stage2_zerogpu(
        ref_image_np=ref_image_np,
        pose_video_np=pose_video_np,
        stage1_data=stage1,
        width=width,
        height=height,
        num_frames=num_frames,
        replace_mode=replace_mode,
        pose_strength=pose_strength,
        turbo_mode=turbo_mode,
        steps=steps,
        cfg=cfg,
        flow_shift=flow_shift,
        distill_lora_strength=distill_lora_strength,
        dpo_lora_strength=dpo_lora_strength,
        seed=seed,
        lazycache_threshold=lazycache_threshold,
    )
    _LAST_LOCAL_TIMINGS["stage2_sec"] = time.time() - t_s2
    return out_uint8, stage1["sam3_mask_uint8"]


def run_scail2_on_kaggle_tunnel(
    tunnel_url: str,
    ref_image_np: np.ndarray,
    pose_video_np: np.ndarray,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    replace_mode: bool,
    sam3_video_prompt: str,
    sam3_image_prompt: str,
    sam3_max_objects: int,
    pose_strength: float,
    steps: int,
    cfg: float,
    flow_shift: float,
    distill_lora_strength: float,
    dpo_lora_strength: float,
    seed: int,
    auto_shutdown: bool = True,
) -> Tuple[np.ndarray, np.ndarray, str]:
    base_url = (tunnel_url or "").strip().rstrip("/") or load_saved_tunnel_url()
    if not is_kaggle_tunnel_alive(base_url):
        base_url, _ = auto_start_kaggle_gpu_worker(base_url)
    save_tunnel_url(base_url)

    ref_uint8 = (np.clip(ref_image_np[0], 0.0, 1.0) * 255.0).astype(np.uint8)
    ref_buf = io.BytesIO()
    PIL.Image.fromarray(ref_uint8).save(ref_buf, format="PNG")
    ref_b64 = base64.b64encode(ref_buf.getvalue()).decode("ascii")

    pose_b64_list: List[str] = []
    for f in pose_video_np:
        f_uint8 = (np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8)
        buf = io.BytesIO()
        PIL.Image.fromarray(f_uint8).save(buf, format="JPEG", quality=95)
        pose_b64_list.append(base64.b64encode(buf.getvalue()).decode("ascii"))

    payload = json.dumps(
        {
            "ref_image_png_b64": ref_b64,
            "ref_image_b64": ref_b64,
            "pose_video_jpegs_b64": pose_b64_list,
            "pose_frames_b64": pose_b64_list,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": int(width),
            "height": int(height),
            "num_frames": int(pose_video_np.shape[0]),
            "replace_mode": bool(replace_mode),
            "sam3_video_prompt": sam3_video_prompt,
            "sam3_image_prompt": sam3_image_prompt,
            "sam3_max_objects": int(sam3_max_objects),
            "pose_strength": float(pose_strength),
            "turbo_mode": True,
            "steps": int(steps),
            "cfg": float(cfg),
            "flow_shift": float(flow_shift),
            "distill_lora_strength": float(distill_lora_strength),
            "dpo_lora_strength": float(dpo_lora_strength),
            "seed": int(seed),
            "auto_shutdown": bool(auto_shutdown),
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/submit_scail2",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            sub_data = json.loads(resp.read().decode("utf-8"))
        job_id = sub_data["job_id"]
        res_data = None
        for _ in range(450):
            time.sleep(4)
            poll_req = urllib.request.Request(f"{base_url}/job_scail2/{job_id}", method="GET")
            with urllib.request.urlopen(poll_req, timeout=30) as p_resp:
                p_data = json.loads(p_resp.read().decode("utf-8"))
            if p_data.get("status") == "done":
                res_data = p_data
                break
            if p_data.get("status") == "error":
                raise RuntimeError(p_data.get("error", "Kaggle worker error"))
        if res_data is None:
            raise RuntimeError("Kaggle 2x T4 timeout")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            req_sync = urllib.request.Request(
                f"{base_url}/generate_scail2",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_sync, timeout=1800) as resp:
                res_data = json.loads(resp.read().decode("utf-8"))
        else:
            raise

    raw_out = res_data.get("output_jpegs_b64") or res_data.get("output_frames_b64") or []
    raw_mask = res_data.get("mask_jpegs_b64") or res_data.get("mask_frames_b64") or []
    out_frames = [
        np.array(PIL.Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB"), dtype=np.uint8)
        for b in raw_out
    ]
    mask_frames = [
        np.array(PIL.Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB"), dtype=np.uint8)
        for b in raw_mask
    ]
    if auto_shutdown:
        auto_stop_kaggle_gpu_worker(base_url)
    shutdown_note = " (Đã tự động TẮT GPU sau khi render xong)" if auto_shutdown else ""
    return (
        np.stack(out_frames, axis=0),
        np.stack(mask_frames, axis=0),
        f"Kaggle 2x T4 (32GB VRAM){shutdown_note} ({base_url})",
    )


def run_scail2_on_modal_cloud(
    token_id: str,
    token_secret: str,
    modal_gpu_label: str,
    budget_cap_usd: float,
    manual_offset_usd: float,
    ref_image_np: np.ndarray,
    pose_video_np: np.ndarray,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    num_frames: int,
    replace_mode: bool,
    sam3_video_prompt: str,
    sam3_image_prompt: str,
    sam3_max_objects: int,
    pose_strength: float,
    turbo_mode: bool,
    steps: int,
    cfg: float,
    flow_shift: float,
    distill_lora_strength: float,
    dpo_lora_strength: float,
    seed: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str, bool]:
    cap = min(29.5, max(1.0, float(budget_cap_usd)))
    offset = max(0.0, float(manual_offset_usd))
    local_ledger = read_local_budget_ledger()
    local_effective_spent = float(local_ledger.get("spent_usd", 0.0)) + offset

    if local_effective_spent + 0.05 >= cap:
        return (
            None,
            None,
            f"🛡️ Đã chạm ngưỡng tự ngắt Modal (${local_effective_spent:.3f}/${cap:.2f}) -> Tự chuyển sang ZeroGPU H200 70GB",
            True,
        )

    client = resolve_modal_client(token_id, token_secret)
    gpu_code = MODAL_GPU_CHOICES.get(modal_gpu_label, "L40S")

    ref_uint8 = (np.clip(ref_image_np[0], 0.0, 1.0) * 255.0).astype(np.uint8)
    ref_buf = io.BytesIO()
    PIL.Image.fromarray(ref_uint8).save(ref_buf, format="PNG")
    ref_png_bytes = ref_buf.getvalue()

    pose_jpegs: List[bytes] = []
    for f in pose_video_np:
        f_uint8 = (np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8)
        buf = io.BytesIO()
        PIL.Image.fromarray(f_uint8).save(buf, format="JPEG", quality=95)
        pose_jpegs.append(buf.getvalue())

    def _call():
        fn = modal.Function.from_name(
            modal_worker.APP_NAME,
            "generate_scail2_modal",
            client=client,
        ).with_options(gpu=gpu_code)
        return fn.remote(
            ref_image_png_bytes=ref_png_bytes,
            pose_video_jpeg_frames=pose_jpegs,
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
            replace_mode=bool(replace_mode),
            sam3_video_prompt=sam3_video_prompt,
            sam3_image_prompt=sam3_image_prompt,
            sam3_max_objects=int(sam3_max_objects),
            pose_strength=float(pose_strength),
            turbo_mode=bool(turbo_mode),
            steps=int(steps),
            cfg=float(cfg),
            flow_shift=float(flow_shift),
            distill_lora_strength=float(distill_lora_strength),
            dpo_lora_strength=float(dpo_lora_strength),
            seed=int(seed),
            gpu_tier_code=gpu_code,
            budget_cap_usd=cap,
            manual_offset_usd=offset,
        )

    try:
        resp_payload = _call()
    except Exception as err:
        err_msg = str(err)
        if "payment method" in err_msg.lower() or "billing" in err_msg.lower():
            return (
                None,
                None,
                "⚠️ Tài khoản Modal chưa gắn thẻ tại modal.com/settings/billing -> Tự động chạy trên ZeroGPU H200 70GB",
                True,
            )
        if "not found" in err_msg.lower() or "notfound" in err_msg.lower():
            try:
                modal_worker.app.deploy(client=client)
                resp_payload = _call()
            except Exception as err2:
                if "payment method" in str(err2).lower():
                    return (
                        None,
                        None,
                        "⚠️ Tài khoản Modal chưa gắn thẻ tại modal.com/settings/billing -> Tự động chạy trên ZeroGPU H200 70GB",
                        True,
                    )
                raise gr.Error(f"Lỗi Modal.com: {err2}")
        else:
            raise gr.Error(f"Lỗi Modal.com: {err_msg}")

    vol_spent_raw = float(resp_payload.get("spent_usd", 0.0)) - offset
    vol_runs = int(resp_payload.get("runs", 0))
    write_local_budget_ledger(max(0.0, vol_spent_raw), vol_runs)

    if resp_payload.get("budget_exceeded"):
        return (
            None,
            None,
            resp_payload.get("message", "🛡️ Đã chạm ngưỡng tự ngắt Modal $28.00 -> Tự chuyển sang ZeroGPU H200"),
            True,
        )

    run_cost = float(resp_payload.get("run_cost_usd", 0.0))
    total_spent = float(resp_payload.get("spent_usd", 0.0))
    desc = f"Modal.com GPU ({gpu_code}) | Chi phí video này: ~${run_cost:.4f} | Tổng tháng: ${total_spent:.4f} / ${cap:.2f}"
    return (
        resp_payload["output_frames_uint8"],
        resp_payload["mask_frames_uint8"],
        desc,
        False,
    )


# ==============================================================================
# 3B. RUNPOD SERVERLESS GPU RUNNER (L40S / RTX 4090 / H100)
# ==============================================================================
def load_saved_runpod_creds() -> Tuple[str, str]:
    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    endpoint_id = os.environ.get("RUNPOD_ENDPOINT_ID", "").strip()
    if api_key and endpoint_id:
        return api_key, endpoint_id
    if RUNPOD_CONFIG_PATH.exists():
        try:
            data = json.loads(RUNPOD_CONFIG_PATH.read_text(encoding="utf-8"))
            return (
                api_key or data.get("api_key", "").strip(),
                endpoint_id or data.get("endpoint_id", "").strip(),
            )
        except Exception:
            pass
    return api_key, endpoint_id


def save_runpod_creds(api_key: str, endpoint_id: str) -> None:
    k = (api_key or "").strip()
    ep = (endpoint_id or "").strip()
    if k and ep:
        os.environ["RUNPOD_API_KEY"] = k
        os.environ["RUNPOD_ENDPOINT_ID"] = ep
        RUNPOD_CONFIG_PATH.write_text(
            json.dumps({"api_key": k, "endpoint_id": ep}),
            encoding="utf-8",
        )


def resolve_runpod_creds(api_key: str, endpoint_id: str) -> Tuple[str, str]:
    k = (api_key or "").strip()
    ep = (endpoint_id or "").strip()
    if not (k and ep):
        saved_k, saved_ep = load_saved_runpod_creds()
        k = k or saved_k
        ep = ep or saved_ep
    if not (k and ep):
        raise gr.Error(
            "Bạn chưa nhập RunPod API Key (rpa_...) và Endpoint ID! "
            "Hãy vào RunPod Console -> Serverless -> Endpoints để lấy thông tin."
        )
    save_runpod_creds(k, ep)
    return k, ep


def check_runpod_endpoint_status(api_key: str, endpoint_id: str) -> str:
    k, ep = resolve_runpod_creds(api_key, endpoint_id)
    url = f"https://api.runpod.ai/v2/{ep}/health"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {k}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise gr.Error(f"Lỗi kiểm tra RunPod Endpoint ({e.code}): {body}")
    except Exception as e:
        raise gr.Error(f"Không thể kết nối RunPod API: {e}")

    workers = data.get("workers", {})
    jobs = data.get("jobs", {})
    return (
        f"🟢 Kết nối thành công RunPod Serverless Endpoint `{ep}`!\n"
        f"• Workers: idle={workers.get('idle', 0)}, ready={workers.get('ready', 0)}, "
        f"running={workers.get('running', 0)}, initializing={workers.get('initializing', 0)}\n"
        f"• Jobs: inQueue={jobs.get('inQueue', 0)}, inProgress={jobs.get('inProgress', 0)}, "
        f"completed={jobs.get('completed', 0)}, failed={jobs.get('failed', 0)}"
    )


def run_scail2_on_runpod_serverless(
    api_key: str,
    endpoint_id: str,
    ref_image_np: np.ndarray,
    pose_video_np: np.ndarray,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    fps: int,
    replace_mode: bool,
    sam3_video_prompt: str,
    sam3_image_prompt: str,
    sam3_max_objects: int,
    pose_strength: float,
    turbo_mode: bool,
    steps: int,
    cfg: float,
    flow_shift: float,
    distill_lora_strength: float,
    dpo_lora_strength: float,
    seed: int,
    lazycache_threshold: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, str]:
    k, ep = resolve_runpod_creds(api_key, endpoint_id)

    ref_uint8 = (np.clip(ref_image_np[0], 0.0, 1.0) * 255.0).astype(np.uint8)
    ref_buf = io.BytesIO()
    PIL.Image.fromarray(ref_uint8).save(ref_buf, format="PNG")
    ref_b64 = base64.b64encode(ref_buf.getvalue()).decode("ascii")

    pose_uint8 = (np.clip(pose_video_np, 0.0, 1.0) * 255.0).astype(np.uint8)
    pose_mp4_bytes = encode_frames_uint8_to_mp4_bytes(pose_uint8, fps=int(fps), crf=16)
    pose_mp4_b64 = base64.b64encode(pose_mp4_bytes).decode("ascii")

    payload = json.dumps(
        {
            "input": {
                "ref_image_png_b64": ref_b64,
                "pose_video_mp4_b64": pose_mp4_b64,
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "width": int(width),
                "height": int(height),
                "target_fps": int(fps),
                "replace_mode": bool(replace_mode),
                "sam3_video_prompt": sam3_video_prompt,
                "sam3_image_prompt": sam3_image_prompt,
                "sam3_max_objects": int(sam3_max_objects),
                "pose_strength": float(pose_strength),
                "turbo_mode": bool(turbo_mode),
                "steps": int(steps),
                "cfg": float(cfg),
                "flow_shift": float(flow_shift),
                "distill_lora_strength": float(distill_lora_strength),
                "dpo_lora_strength": float(dpo_lora_strength),
                "lazycache_threshold": float(lazycache_threshold),
                "color_match_strength": 0.0,
                "seed": int(seed),
            }
        }
    ).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {k}",
    }
    req = urllib.request.Request(
        f"https://api.runpod.ai/v2/{ep}/run",
        data=payload,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            sub_data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise gr.Error(f"Lỗi gửi Job lên RunPod ({e.code}): {body}")

    job_id = sub_data.get("id")
    if not job_id:
        raise RuntimeError(f"RunPod không trả về job_id: {sub_data}")

    out_data: Optional[Dict[str, Any]] = None
    for _ in range(600):
        time.sleep(3)
        poll_req = urllib.request.Request(
            f"https://api.runpod.ai/v2/{ep}/status/{job_id}",
            headers={"Authorization": f"Bearer {k}"},
            method="GET",
        )
        with urllib.request.urlopen(poll_req, timeout=30) as p_resp:
            p_data = json.loads(p_resp.read().decode("utf-8"))
        status = p_data.get("status")
        if status == "COMPLETED":
            out_data = p_data.get("output") or {}
            break
        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            raise RuntimeError(f"RunPod job {status}: {p_data.get('error') or p_data}")

    if out_data is None:
        raise RuntimeError("RunPod Serverless job timeout sau 30 phút.")
    if not out_data.get("ok", True) or "output_video_mp4_b64" not in out_data:
        raise RuntimeError(f"RunPod worker lỗi: {out_data}")

    out_mp4_bytes = base64.b64decode(out_data["output_video_mp4_b64"])
    out_frames = decode_mp4_bytes_to_frames_uint8(out_mp4_bytes)

    if out_data.get("mask_video_mp4_b64"):
        mask_mp4_bytes = base64.b64decode(out_data["mask_video_mp4_b64"])
        mask_frames = decode_mp4_bytes_to_frames_uint8(mask_mp4_bytes)
    else:
        mask_frames = np.zeros_like(out_frames)

    gpu_name = out_data.get("gpu_name", "RunPod GPU")
    return out_frames, mask_frames, f"RunPod Serverless ({gpu_name}, Endpoint: {ep})"


# ==============================================================================
# 3C. IMPORT / EXPORT WORKFLOW CONFIGURATION JSON & PRESETS
# ==============================================================================
def list_builtin_json_presets() -> List[str]:
    if not PRESETS_DIR.exists():
        return []
    return sorted([p.name for p in PRESETS_DIR.glob("*.json") if p.is_file()])


def export_studio_config_json(
    animaker_mode_key: str,
    prompt: str,
    negative_prompt: str,
    resolution_label: str,
    target_fps: int,
    enable_fps_2x: bool,
    start_sec: float,
    duration_sec: float,
    steps: int,
    lazycache_threshold: float,
    color_match_strength: float,
    sam3_video_prompt: str,
    sam3_image_prompt: str,
    sam3_max_objects: int,
    turbo_mode: bool,
    distill_lora_strength: float,
    dpo_lora_strength: float,
    pose_strength: float,
    cfg: float,
    flow_shift: float,
    seed: int,
    randomize_seed: bool,
    keep_original_audio: bool,
) -> Tuple[str, str, str]:
    cfg_dict: Dict[str, Any] = {
        "preset_name": "Wan Studio Custom Export",
        "animaker_mode_key": animaker_mode_key if animaker_mode_key in ANIMAKER_MODES else "motion_transfer",
        "prompt": prompt or "一个女人在跳舞",
        "negative_prompt": negative_prompt or "bad video",
        "resolution_label": resolution_label if resolution_label in RESOLUTION_PRESETS else "9:16 Dọc HD (704x1248)",
        "target_fps": int(target_fps),
        "enable_fps_2x": bool(enable_fps_2x),
        "start_sec": float(start_sec),
        "duration_sec": float(duration_sec),
        "steps": int(steps),
        "lazycache_threshold": float(lazycache_threshold),
        "color_match_strength": float(color_match_strength),
        "sam3_video_prompt": sam3_video_prompt or "person",
        "sam3_image_prompt": sam3_image_prompt or "person",
        "sam3_max_objects": max(1, int(sam3_max_objects)),
        "turbo_mode": bool(turbo_mode),
        "distill_lora_strength": float(distill_lora_strength),
        "dpo_lora_strength": float(dpo_lora_strength),
        "pose_strength": float(pose_strength),
        "cfg": float(cfg),
        "flow_shift": float(flow_shift),
        "seed": int(seed),
        "randomize_seed": bool(randomize_seed),
        "keep_original_audio": bool(keep_original_audio),
    }
    json_str = json.dumps(cfg_dict, ensure_ascii=False, indent=2)
    out_dir = Path(tempfile.gettempdir()) / "wan_exported_configs"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    out_path = str(out_dir / f"wan_scail2_config_{ts}.json")
    Path(out_path).write_text(json_str, encoding="utf-8")
    return out_path, json_str, f"📤 Đã xuất cấu hình JSON thành công! ({out_path})"


def import_studio_config_json(
    uploaded_file: Any,
    builtin_preset_name: str,
) -> Tuple[Any, ...]:
    src_label = ""
    raw_text = ""
    if uploaded_file is not None:
        fpath = uploaded_file if isinstance(uploaded_file, (str, Path)) else getattr(uploaded_file, "name", None)
        if fpath and Path(fpath).exists():
            raw_text = Path(fpath).read_text(encoding="utf-8")
            src_label = Path(fpath).name
    if not raw_text and builtin_preset_name:
        preset_path = PRESETS_DIR / builtin_preset_name
        if preset_path.exists():
            raw_text = preset_path.read_text(encoding="utf-8")
            src_label = preset_path.name
    if not raw_text:
        raise gr.Error("Vui lòng chọn một Preset có sẵn hoặc tải lên file cấu hình .json!")

    try:
        data = json.loads(raw_text)
    except Exception as exc:
        raise gr.Error(f"File JSON không hợp lệ: {exc}")
    if not isinstance(data, dict):
        raise gr.Error("Nội dung JSON phải là một object {...} hợp lệ.")

    mode_key = str(data.get("animaker_mode_key", "motion_transfer"))
    if mode_key not in ANIMAKER_MODES:
        mode_key = "motion_transfer"

    res_label = str(data.get("resolution_label", "9:16 Dọc HD (704x1248)"))
    if res_label not in RESOLUTION_PRESETS:
        res_label = "9:16 Dọc HD (704x1248)"

    fps_raw = int(data.get("target_fps", 16))
    target_fps = 16 if fps_raw <= 20 else 24

    enable_fps_2x = bool(data.get("enable_fps_2x", target_fps == 16))
    start_sec = max(0.0, min(30.0, float(data.get("start_sec", 0.0))))
    duration_sec = max(0.0, min(15.0, float(data.get("duration_sec", 5.0))))
    steps = max(4, min(20, int(data.get("steps", 8))))
    lazycache_threshold = max(0.0, min(0.35, float(data.get("lazycache_threshold", 0.0))))
    color_match_strength = max(0.0, min(0.80, float(data.get("color_match_strength", 0.0))))
    sam3_video_prompt = str(data.get("sam3_video_prompt", "person"))
    sam3_image_prompt = str(data.get("sam3_image_prompt", "person"))
    sam3_max_objects = max(1, int(data.get("sam3_max_objects", 1)))
    turbo_mode = bool(data.get("turbo_mode", True))
    distill_lora = max(0.0, min(1.2, float(data.get("distill_lora_strength", 0.65))))
    dpo_lora = max(0.0, min(1.2, float(data.get("dpo_lora_strength", 1.0))))
    pose_strength = max(0.3, min(1.5, float(data.get("pose_strength", 0.8))))
    cfg_val = max(1.0, min(7.0, float(data.get("cfg", 1.0))))
    flow_shift = max(1.0, min(8.0, float(data.get("flow_shift", 5.0))))
    seed_val = int(data.get("seed", 42))
    randomize_seed = bool(data.get("randomize_seed", False))
    keep_audio = bool(data.get("keep_original_audio", True))
    prompt_val = str(data.get("prompt", "一个女人在跳舞"))
    neg_prompt_val = str(data.get("negative_prompt", "bad video"))

    pretty_json = json.dumps(data, ensure_ascii=False, indent=2)
    preset_desc = data.get("preset_name") or src_label
    status_msg = (
        f"📥 Đã nhập & áp dụng cấu hình: {preset_desc} ({src_label})\n"
        f"• Độ phân giải: {res_label} | FPS: {target_fps} (2x Nội suy: {'BẬT' if enable_fps_2x else 'TẮT'}) | "
        f"Thời lượng: {duration_sec}s | Steps: {steps} | LazyCache: {lazycache_threshold:.2f} | Color Match: {color_match_strength:.2f} | Distill LoRA: {distill_lora}"
    )
    return (
        mode_key,
        prompt_val,
        neg_prompt_val,
        res_label,
        target_fps,
        enable_fps_2x,
        start_sec,
        duration_sec,
        steps,
        lazycache_threshold,
        color_match_strength,
        sam3_video_prompt,
        sam3_image_prompt,
        sam3_max_objects,
        turbo_mode,
        distill_lora,
        dpo_lora,
        pose_strength,
        cfg_val,
        flow_shift,
        seed_val,
        randomize_seed,
        keep_audio,
        pretty_json,
        status_msg,
    )


# ==============================================================================
# 4. MAIN SCAIL-2 + SAM 3.1 ORCHESTRATOR (100% MATCHING ANIMAKER.DEV)
# ==============================================================================
def generate_scail2_studio(
    ref_image: Optional[PIL.Image.Image],
    driving_video: Optional[str],
    animaker_mode_key: str,
    prompt: str,
    negative_prompt: str,
    resolution_label: str,
    sam3_video_prompt: str,
    sam3_image_prompt: str,
    sam3_max_objects: int,
    start_sec: float,
    duration_sec: float,
    target_fps: int,
    enable_fps_2x: bool,
    turbo_mode: bool,
    steps: int,
    cfg: float,
    pose_strength: float,
    flow_shift: float,
    distill_lora_strength: float,
    dpo_lora_strength: float,
    lazycache_threshold: float,
    color_match_strength: float,
    seed: int,
    randomize_seed: bool,
    keep_original_audio: bool,
    compute_backend: str,
    tunnel_url: str,
    kaggle_auto_shutdown: bool,
    modal_token_id: str,
    modal_token_secret: str,
    modal_gpu_label: str,
    modal_budget_cap: float,
    modal_manual_offset: float,
    runpod_api_key: str,
    runpod_endpoint_id: str,
) -> Tuple[str, str, str, int, str]:
    t0 = time.time()
    if ref_image is None:
        raise gr.Error("Vui lòng tải lên Ảnh nhân vật gốc (Node 30 LoadImage / 参考图片).")
    if not driving_video:
        raise gr.Error("Vui lòng tải lên Video chuyển động mẫu (Node 33 VHS_LoadVideo / 参考视频).")

    replace_mode = animaker_mode_key == "character_replace"

    if not prompt or not prompt.strip():
        prompt = "一个女人在跳舞"

    if randomize_seed or int(seed) < 0:
        seed = int(np.random.randint(1, 2_147_483_647))
    else:
        seed = int(seed)

    target_w, target_h = RESOLUTION_PRESETS.get(
        resolution_label,
        (512, 896),
    )
    fps = int(target_fps)

    # --- STEP 1: Prepare inputs on CPU (and ensure models on local host if using ZeroGPU) ---
    t_cpu_start = time.time()
    if compute_backend == BACKEND_ZEROGPU:
        setup_scail2_on_cpu()

    ref_image_np, pose_video_np, num_frames, actual_duration, target_w, target_h = prepare_scail2_inputs_on_cpu(
        ref_image=ref_image,
        driving_video_path=driving_video,
        start_sec=float(start_sec),
        duration_sec=float(duration_sec),
        target_w=target_w,
        target_h=target_h,
        target_fps=fps,
    )
    cpu_prep_sec = time.time() - t_cpu_start

    # --- STEP 2: Run SCAIL-2 14B + SAM 3.1 on GPU (RunPod, H200 70GB, Kaggle 2x T4 Tunnel, or Modal.com) ---
    t_gpu_start = time.time()
    out_frames_uint8 = None
    mask_frames_uint8 = None
    backend_used = ""

    try:
        if compute_backend == BACKEND_RUNPOD:
            out_frames_uint8, mask_frames_uint8, backend_used = run_scail2_on_runpod_serverless(
                api_key=runpod_api_key,
                endpoint_id=runpod_endpoint_id,
                ref_image_np=ref_image_np,
                pose_video_np=pose_video_np,
                prompt=prompt.strip(),
                negative_prompt=(negative_prompt or "bad video").strip(),
                width=target_w,
                height=target_h,
                fps=fps,
                replace_mode=replace_mode,
                sam3_video_prompt=sam3_video_prompt,
                sam3_image_prompt=sam3_image_prompt,
                sam3_max_objects=int(sam3_max_objects),
                pose_strength=float(pose_strength),
                turbo_mode=bool(turbo_mode),
                steps=int(steps),
                cfg=float(cfg),
                flow_shift=float(flow_shift),
                distill_lora_strength=float(distill_lora_strength),
                dpo_lora_strength=float(dpo_lora_strength),
                seed=seed,
                lazycache_threshold=float(lazycache_threshold),
            )
        elif compute_backend == BACKEND_TUNNEL:
            out_frames_uint8, mask_frames_uint8, backend_used = run_scail2_on_kaggle_tunnel(
                tunnel_url=tunnel_url,
                ref_image_np=ref_image_np,
                pose_video_np=pose_video_np,
                prompt=prompt.strip(),
                negative_prompt=(negative_prompt or "bad video").strip(),
                width=target_w,
                height=target_h,
                replace_mode=replace_mode,
                sam3_video_prompt=sam3_video_prompt,
                sam3_image_prompt=sam3_image_prompt,
                sam3_max_objects=int(sam3_max_objects),
                pose_strength=float(pose_strength),
                steps=int(steps),
                cfg=float(cfg),
                flow_shift=float(flow_shift),
                distill_lora_strength=float(distill_lora_strength),
                dpo_lora_strength=float(dpo_lora_strength),
                seed=seed,
                auto_shutdown=bool(kaggle_auto_shutdown),
            )
        elif compute_backend == BACKEND_MODAL:
            out_frames_uint8, mask_frames_uint8, backend_used, fallback_h200 = run_scail2_on_modal_cloud(
                token_id=modal_token_id,
                token_secret=modal_token_secret,
                modal_gpu_label=modal_gpu_label,
                budget_cap_usd=float(modal_budget_cap),
                manual_offset_usd=float(modal_manual_offset),
                ref_image_np=ref_image_np,
                pose_video_np=pose_video_np,
                prompt=prompt.strip(),
                negative_prompt=(negative_prompt or "bad video").strip(),
                width=target_w,
                height=target_h,
                num_frames=num_frames,
                replace_mode=replace_mode,
                sam3_video_prompt=sam3_video_prompt,
                sam3_image_prompt=sam3_image_prompt,
                sam3_max_objects=int(sam3_max_objects),
                pose_strength=float(pose_strength),
                turbo_mode=bool(turbo_mode),
                steps=int(steps),
                cfg=float(cfg),
                flow_shift=float(flow_shift),
                distill_lora_strength=float(distill_lora_strength),
                dpo_lora_strength=float(dpo_lora_strength),
                seed=seed,
            )
            if fallback_h200 or out_frames_uint8 is None:
                out_frames_uint8, mask_frames_uint8 = run_scail2_on_h200_zerogpu(
                    ref_image_np=ref_image_np,
                    pose_video_np=pose_video_np,
                    prompt=prompt.strip(),
                    negative_prompt=(negative_prompt or "bad video").strip(),
                    width=target_w,
                    height=target_h,
                    num_frames=num_frames,
                    replace_mode=replace_mode,
                    sam3_video_prompt=sam3_video_prompt,
                    sam3_image_prompt=sam3_image_prompt,
                    sam3_max_objects=int(sam3_max_objects),
                    pose_strength=float(pose_strength),
                    turbo_mode=bool(turbo_mode),
                    steps=int(steps),
                    cfg=float(cfg),
                    flow_shift=float(flow_shift),
                    distill_lora_strength=float(distill_lora_strength),
                    dpo_lora_strength=float(dpo_lora_strength),
                    seed=seed,
                    lazycache_threshold=float(lazycache_threshold),
                )
        else:
            out_frames_uint8, mask_frames_uint8 = run_scail2_on_h200_zerogpu(
                ref_image_np=ref_image_np,
                pose_video_np=pose_video_np,
                prompt=prompt.strip(),
                negative_prompt=(negative_prompt or "bad video").strip(),
                width=target_w,
                height=target_h,
                num_frames=num_frames,
                replace_mode=replace_mode,
                sam3_video_prompt=sam3_video_prompt,
                sam3_image_prompt=sam3_image_prompt,
                sam3_max_objects=int(sam3_max_objects),
                pose_strength=float(pose_strength),
                turbo_mode=bool(turbo_mode),
                steps=int(steps),
                cfg=float(cfg),
                flow_shift=float(flow_shift),
                distill_lora_strength=float(distill_lora_strength),
                dpo_lora_strength=float(dpo_lora_strength),
                seed=seed,
                lazycache_threshold=float(lazycache_threshold),
            )
            sage_flag = "ON" if is_sage_attention_active() else "OFF"
            backend_used = f"{LOCAL_GPU_DISPLAY_NAME} | SageAttention: {sage_flag}"
    except BaseException as gpu_err:
        import traceback
        tb_str = traceback.format_exc()
        print(f"[SCAIL2-ERROR] {type(gpu_err).__name__}: {gpu_err}\n{tb_str}", flush=True)
        updated_badge = format_budget_badge(float(modal_budget_cap), float(modal_manual_offset))
        return None, None, f"❌ CHI TIẾT LỖI GPU: {type(gpu_err).__name__}: {gpu_err}\n{tb_str}", seed, updated_badge

    gpu_infer_sec = time.time() - t_gpu_start

    # --- STEP 3: Node 357 (Global LAB Reference Color Match) + Node 356 (Optional 2x FPS Interpolation) + BT.709 libx264 + Node 358 ---
    t_post_start = time.time()
    color_match_sec = 0.0
    cm_val = float(color_match_strength)
    if cm_val > 0.0 and out_frames_uint8 is not None:
        t_cm = time.time()
        ref_color_u8 = (
            np.clip(pose_video_np[0] if replace_mode else ref_image_np[0], 0.0, 1.0) * 255.0
        ).round().astype(np.uint8)
        out_frames_uint8 = match_video_color_to_reference(
            out_frames_uint8,
            ref_color_u8,
            strength=cm_val,
        )
        color_match_sec = time.time() - t_cm

    out_fps = fps
    interp_sec = 0.0
    if enable_fps_2x and out_frames_uint8 is not None and out_frames_uint8.shape[0] >= 2:
        t_interp = time.time()
        out_frames_uint8 = interpolate_frames_2x(out_frames_uint8)
        out_fps = fps * 2
        interp_sec = time.time() - t_interp

    final_video_path = encode_scail2_video_on_cpu(
        frames_uint8=out_frames_uint8,
        fps=out_fps,
        driving_video_path=driving_video,
        start_sec=float(start_sec),
        duration_sec=actual_duration,
        keep_audio=bool(keep_original_audio),
        hd_upscale_sharpen=True,
        prefix="Animaker_Motion_SCAIL2_HD",
        save_to_workspace=True,
    )
    mask_preview_path = encode_scail2_video_on_cpu(
        frames_uint8=mask_frames_uint8,
        fps=fps,
        driving_video_path=None,
        keep_audio=False,
        hd_upscale_sharpen=False,
        prefix="SAM3_Colored_Mask",
        save_to_workspace=False,
    )
    cpu_post_sec = time.time() - t_post_start
    total_sec = time.time() - t0

    updated_badge = format_budget_badge(float(modal_budget_cap), float(modal_manual_offset))
    mode_str = "Character Replace (替换 - Node 271=true)" if replace_mode else "Motion Transfer (迁移 - Node 271=false)"

    stage_detail = ""
    if compute_backend == BACKEND_ZEROGPU and _LAST_LOCAL_TIMINGS:
        s1_t = _LAST_LOCAL_TIMINGS.get("stage1_sec", 0.0)
        s2_t = _LAST_LOCAL_TIMINGS.get("stage2_sec", 0.0)
        stage_detail = f" (Stage1 SAM3/Text: {s1_t:.1f}s | Stage2 Diffusion/VAE: {s2_t:.1f}s)"

    fps_str = f"{fps} -> {out_fps} FPS (Node 356 Occlusion RAFT 2x: {interp_sec:.1f}s)" if enable_fps_2x else f"{fps} FPS"
    lc_str = f"LazyCache={float(lazycache_threshold):.2f}" if float(lazycache_threshold) > 0.0 else "LazyCache=OFF"
    cm_str = f"LAB Match={cm_val:.2f} ({color_match_sec:.1f}s)" if cm_val > 0.0 else "LAB Match=OFF"
    ws_note = " | Đã sao lưu tại /workspace/outputs/" if Path("/workspace").exists() else ""

    status_report = (
        f"✅ Hoàn tất tạo Video bằng SCAIL-2 14B + SAM 3.1 (Chuẩn Animaker.dev)!\n"
        f"• Chế độ: {mode_str}\n"
        f"• Nguồn GPU: {backend_used} | {lc_str} | {cm_str} | BT.709\n"
        f"• {updated_badge}\n"
        f"• Kích thước: {target_w}x{target_h} @ {fps_str} | Số frame gốc: {num_frames} ({actual_duration:.1f}s){ws_note}\n"
        f"• Thời gian CPU/Post: {cpu_prep_sec + cpu_post_sec:.1f}s | Thời gian GPU: {gpu_infer_sec:.1f}s{stage_detail} | Tổng: {total_sec:.1f}s\n"
        f"• Seed: {seed}"
    )
    return final_video_path, mask_preview_path, status_report, seed, updated_badge


# ==============================================================================
# 5. GRADIO 5 STUDIO UI (EXACT 10 INPUT NODES OF ANIMAKER.DEV WORKFLOW 2067080216358514690)
# ==============================================================================
CUSTOM_CSS = """
.gradio-container {
    max-width: 1420px !important;
    margin: 0 auto !important;
}
.studio-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #311042 100%);
    border: 1px solid rgba(139, 92, 246, 0.35);
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 14px;
    color: #f8fafc;
}
.studio-banner h1 {
    margin: 0 0 6px 0;
    font-size: 1.52rem;
    font-weight: 700;
    color: #ffffff;
}
.studio-banner p {
    margin: 0;
    font-size: 0.93rem;
    color: #cbd5e1;
}
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
}
.studio-badge {
    background: rgba(255, 255, 255, 0.09);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 999px;
    padding: 3px 11px;
    font-size: 0.78rem;
    color: #e2e8f0;
}
"""

_init_tid, _init_tsec = load_saved_modal_creds()
_init_tunnel_url = load_saved_tunnel_url()
_init_rp_key, _init_rp_ep = load_saved_runpod_creds()
_builtin_presets = list_builtin_json_presets()
_default_preset = (
    "hd_9_16_cinema_24fps.json"
    if "hd_9_16_cinema_24fps.json" in _builtin_presets
    else ("hd_9_16_pro_1500vnd.json" if "hd_9_16_pro_1500vnd.json" in _builtin_presets else (_builtin_presets[0] if _builtin_presets else None))
)
_default_preset_json = ""
if _default_preset and (PRESETS_DIR / _default_preset).exists():
    _default_preset_json = (PRESETS_DIR / _default_preset).read_text(encoding="utf-8")

POSTMAN_SAMPLE_JSON = """{
  "input": {
    "ref_image_url": "https://example.com/character.png",
    "driving_video_url": "https://example.com/dance.mp4",
    "prompt": "一个女人在跳舞",
    "negative_prompt": "bad video",
    "width": 704,
    "height": 1248,
    "target_fps": 24,
    "enable_fps_2x": false,
    "start_sec": 0.0,
    "duration_sec": 5.0,
    "replace_mode": false,
    "steps": 8,
    "cfg": 1.0,
    "pose_strength": 0.8,
    "flow_shift": 5.0,
    "distill_lora_strength": 0.65,
    "dpo_lora_strength": 1.0,
    "lazycache_threshold": 0.0,
    "color_match_strength": 0.0,
    "keep_audio": true,
    "hd_upscale_sharpen": true,
    "seed": 42
  }
}"""

with gr.Blocks(
    title="SCAIL-2 14B + SAM 3.1 Motion Studio (Chuẩn 100% Animaker.dev)",
    css=CUSTOM_CSS,
    theme=gr.themes.Soft(),
) as demo:
    gr.HTML(
        """
        <div class="studio-banner">
            <h1>🎬 SCAIL-2 14B + SAM 3.1 Motion Control Studio (Chuẩn Kiến Trúc Animaker.dev)</h1>
            <p>
                Chạy trực tiếp workflow <b>SCAIL2_纯血官流（单图）</b> trên nền <b>ComfyUI Native (PR#14373)</b>:
                <b>Wan 2.1 14B SCAIL-2 (In-Context 3D Motion & Clothing Physics)</b> +
                <b>SAM 3.1 Multiplex (Tách chủ thể tự động ở Ảnh gốc & Video mẫu)</b> +
                <b>WanContextWindowsManual (81, overlap=29, overlap-linear)</b> +
                <b>DPO LoRA (1.0) + LightX2V 6-Step Turbo LoRA (1.0) + pose_strength=0.8</b>.
            </p>
            <div class="badge-row">
                <span class="studio-badge">🧠 Checkpoint: wan2.1_14B_SCAIL_2_fp8_scaled + DPO LoRA 1.0 + LightX2V 1.0</span>
                <span class="studio-badge">✂️ Matting: sam3.1_multiplex_fp16 (SAM3 Video & Image Track)</span>
                <span class="studio-badge">🔥 ZeroGPU H200 70GB + Kaggle 2x T4 32GB (30h/tuần Free) + Modal $28 Khóa Tự Ngắt</span>
            </div>
        </div>
        """
    )

    with gr.Row():
        # LEFT COLUMN: 10 ANIMAKER.DEV INPUT NODES & GPU BACKEND
        with gr.Column(scale=5):
            compute_backend_input = gr.Radio(
                label="🔥 Nguồn GPU Chạy SCAIL-2 14B + SAM 3.1",
                choices=[
                    BACKEND_ZEROGPU,
                    BACKEND_RUNPOD,
                    BACKEND_TUNNEL,
                    BACKEND_MODAL,
                ],
                value=BACKEND_ZEROGPU,
            )

            tunnel_url_input = gr.Textbox(
                label="🌐 Remote Dual-GPU Worker Endpoint (2x T4 32GB VRAM / L4 API URL)",
                value=_init_tunnel_url,
                placeholder="https://your-remote-gpu-worker-endpoint",
            )
            with gr.Row():
                kaggle_auto_shutdown_input = gr.Checkbox(
                    label="🛑 Tự động Bật GPU Kaggle khi bấm Render & Tự động Tắt ngay khi Render xong (Tiết kiệm 100% quota 30h/tuần)",
                    value=True,
                    scale=3,
                )
                kaggle_start_btn = gr.Button("🟢 Bật GPU Kaggle Ngay", size="sm", scale=1)
                kaggle_stop_btn = gr.Button("🛑 Tắt GPU Kaggle Ngay", size="sm", scale=1)

            with gr.Row():
                ref_image_input = gr.Image(
                    label="Node 30 (LoadImage): Ảnh nhân vật gốc (参考图片 / Reference Image)",
                    type="pil",
                    height=290,
                )
                driving_video_input = gr.Video(
                    label="Node 33 (VHS_LoadVideo): Video chuyển động mẫu (参考视频 / Reference Video)",
                    height=290,
                )

            animaker_mode_input = gr.Radio(
                label="Node 271 (PrimitiveBoolean): Chế độ SCAIL-2 (Motion Transfer 迁移 vs Character Replace 替换)",
                choices=[(v, k) for k, v in ANIMAKER_MODES.items()],
                value="motion_transfer",
            )

            prompt_input = gr.Textbox(
                label="Node 3 (CLIPTextEncode): Prompt cho UMT5-XXL (Chuẩn RunningHub: 一个女人在跳舞)",
                value="一个女人在跳舞",
                lines=2,
            )

            with gr.Row():
                resolution_input = gr.Dropdown(
                    label="Node 287 & 288: Kích thước (Khuyên dùng 704x1248 HD / 608x1088, tránh 480p bệt)",
                    choices=list(RESOLUTION_PRESETS.keys()),
                    value="9:16 Dọc HD (704x1248)",
                    scale=3,
                )
                fps_input = gr.Slider(
                    label="FPS Diffusion (24 FPS mượt gốc | 16 FPS = 1 cửa sổ nhanh + rẻ)",
                    minimum=16,
                    maximum=24,
                    step=8,
                    value=24,
                    scale=2,
                )

            enable_fps_2x_input = gr.Checkbox(
                label="✨ Node 356: Nội suy mượt 2x FPS (Occlusion-Aware GPU RAFT-Large, chống bóng mờ)",
                value=False,
            )

            with gr.Row():
                start_sec_input = gr.Slider(
                    label="⏱️ Cắt Video mẫu từ giây thứ",
                    minimum=0.0,
                    maximum=30.0,
                    step=0.5,
                    value=0.0,
                )
                duration_sec_input = gr.Slider(
                    label="Node 285: Độ dài (5.0s chuẩn nhanh | 10.0s = 241 frames)",
                    minimum=0.0,
                    maximum=15.0,
                    step=0.5,
                    value=5.0,
                )
                steps_input = gr.Slider(
                    label="⚡ Node 331: Số bước Sampling (8 steps chuẩn sắc nét, chống bệt)",
                    minimum=4,
                    maximum=20,
                    step=1,
                    value=8,
                )

            with gr.Row():
                lazycache_threshold_input = gr.Slider(
                    label="🚀 Node 355: LazyCache Step-Skip (chỉ dùng khi >=15 steps, 0=TẮT cho LightX2V 6-8 steps)",
                    minimum=0.0,
                    maximum=0.35,
                    step=0.05,
                    value=0.0,
                )
                color_match_strength_input = gr.Slider(
                    label="🎨 Node 357: Cân bằng màu LAB theo Ảnh gốc (0.0=Màu nguyên bản, chỉ kéo nhẹ nếu thiếu sáng)",
                    minimum=0.0,
                    maximum=0.80,
                    step=0.05,
                    value=0.0,
                )

            with gr.Accordion("✂️ Cấu hình SAM 3.1 Matting (Nodes 275, 87, 320) & LoRA SCAIL-2 (Chuẩn rh_dump.json)", open=False):
                with gr.Row():
                    sam3_video_prompt_input = gr.Textbox(
                        label="Node 275: Prompt SAM3 Video Matting (sam3 视频抠图)",
                        value="person",
                    )
                    sam3_image_prompt_input = gr.Textbox(
                        label="Node 87: Prompt SAM3 Image Cutout (sam3 图片抠图)",
                        value="person",
                    )
                    sam3_max_objects_input = gr.Number(
                        label="Node 320: Số người tách (sam3抠除数量)",
                        value=1,
                        precision=0,
                    )
                with gr.Row():
                    turbo_mode_input = gr.Checkbox(
                        label="Bật LightX2V Turbo Mode (CFG=1.0)",
                        value=True,
                    )
                    distill_lora_input = gr.Slider(
                        label="Node 11: LightX2V Distill LoRA Strength (0.65 sắc nét, màu nguyên bản)",
                        minimum=0.0,
                        maximum=1.2,
                        step=0.05,
                        value=0.65,
                    )
                    dpo_lora_input = gr.Slider(
                        label="Node 241: SCAIL-2 DPO LoRA Strength (Chuẩn 1.0)",
                        minimum=0.0,
                        maximum=1.2,
                        step=0.05,
                        value=1.0,
                    )
                with gr.Row():
                    pose_strength_input = gr.Slider(
                        label="Node 335: Pose Latent Strength (Chuẩn 0.80 chống mờ)",
                        minimum=0.3,
                        maximum=1.5,
                        step=0.05,
                        value=0.8,
                    )
                    cfg_input = gr.Slider(
                        label="Node 15: CFG Scale (Chuẩn 1.0)",
                        minimum=1.0,
                        maximum=7.0,
                        step=0.5,
                        value=1.0,
                    )
                    flow_shift_input = gr.Slider(
                        label="Node 6: ModelSamplingSD3 Shift (Chuẩn 5.0)",
                        minimum=1.0,
                        maximum=8.0,
                        step=0.5,
                        value=5.0,
                    )
                with gr.Row():
                    seed_input = gr.Number(label="Seed", value=42, precision=0)
                    randomize_seed_input = gr.Checkbox(label="Ngẫu nhiên Seed", value=False)
                    keep_audio_input = gr.Checkbox(label="Ghép âm thanh gốc (ffmpeg libx264 CRF 19)", value=True)
                negative_prompt_input = gr.Textbox(
                    label="Node 4: Negative Prompt (Chuẩn RunningHub: bad video)",
                    value="bad video",
                    lines=1,
                )

            with gr.Accordion("☁️ Tích hợp Modal.com ($30/tháng Free) + 🛡️ Khóa Tự Ngắt Bảo Vệ Thẻ ở $28.00", open=False):
                modal_budget_status_box = gr.Textbox(
                    label="🛡️ Trạng thái Bộ Đếm Bảo Vệ Thẻ Modal.com",
                    value=format_budget_badge(28.0, 0.0),
                    interactive=False,
                )
                with gr.Row():
                    modal_budget_cap_input = gr.Slider(
                        label="🛡️ Ngưỡng tự khóa Modal ($/tháng - Mặc định $28.00)",
                        minimum=1.0,
                        maximum=29.0,
                        step=0.5,
                        value=28.0,
                        scale=3,
                    )
                    modal_manual_offset_input = gr.Number(
                        label="💵 Đã dùng trước đó trên Modal ($)",
                        value=0.0,
                        minimum=0.0,
                        maximum=30.0,
                        step=0.5,
                        scale=2,
                    )
                with gr.Row():
                    modal_token_id_input = gr.Textbox(
                        label="🔑 Modal Token ID (ak-...)",
                        value=_init_tid,
                        scale=2,
                    )
                    modal_token_secret_input = gr.Textbox(
                        label="🔒 Modal Token Secret (as-...)",
                        value=_init_tsec,
                        type="password",
                        scale=2,
                    )
                with gr.Row():
                    modal_gpu_input = gr.Dropdown(
                        label="🎛️ Chọn GPU trên Modal.com",
                        choices=list(MODAL_GPU_CHOICES.keys()),
                        value="L40S (48 GB VRAM - ~$0.032/phút - Khuyên dùng cho SCAIL-2 14B)",
                        scale=3,
                    )
                    modal_deploy_btn = gr.Button(
                        "⚡ 1-Click Deploy SCAIL-2 Worker lên Modal.com",
                        variant="secondary",
                        scale=2,
                    )

            with gr.Accordion("🚀 Tích hợp RunPod Serverless GPU (L40S / RTX 4090 / H100) & Mẫu Postman API", open=False):
                with gr.Row():
                    runpod_api_key_input = gr.Textbox(
                        label="🔑 RunPod API Key (rpa_...)",
                        value=_init_rp_key,
                        type="password",
                        scale=2,
                    )
                    runpod_endpoint_id_input = gr.Textbox(
                        label="🆔 RunPod Endpoint ID",
                        value=_init_rp_ep,
                        placeholder="vd: abc123xyz456",
                        scale=2,
                    )
                    runpod_check_btn = gr.Button(
                        "🔍 Kiểm tra kết nối RunPod Serverless",
                        variant="secondary",
                        scale=1,
                    )
                gr.Markdown(
                    "**Gọi trực tiếp bằng Postman / REST API:** `POST https://api.runpod.ai/v2/<ENDPOINT_ID>/run` "
                    "(Header `Authorization: Bearer <RUNPOD_API_KEY>`) -> Poll `GET .../status/<JOB_ID>`:"
                )
                gr.Code(
                    value=POSTMAN_SAMPLE_JSON,
                    language="json",
                    label="📋 Mẫu Body JSON chuẩn 9:16 HD (704x1248) cho Postman",
                )

            with gr.Accordion("📂 Nhập / Xuất Cấu Hình JSON (Preset 1-Click 1.200đ – 1.500đ/video HD)", open=True):
                with gr.Row():
                    preset_dropdown = gr.Dropdown(
                        label="⚡ Chọn Preset Cấu Hình Sẵn (presets/*.json)",
                        choices=_builtin_presets,
                        value=_default_preset,
                        scale=3,
                    )
                    import_json_file = gr.File(
                        label="📁 Hoặc Upload File .json từ máy",
                        file_types=[".json"],
                        scale=2,
                    )
                with gr.Row():
                    import_json_btn = gr.Button(
                        "📥 Nhập & Áp Dụng Cấu Hình JSON",
                        variant="secondary",
                    )
                    export_json_btn = gr.Button(
                        "📤 Xuất Cấu Hình Hiện Tại Ra JSON",
                        variant="secondary",
                    )
                with gr.Row():
                    export_json_file = gr.File(
                        label="💾 Tải File JSON Đã Xuất",
                        interactive=False,
                        scale=2,
                    )
                    config_json_preview = gr.Code(
                        value=_default_preset_json,
                        language="json",
                        label="🧾 Xem trước Cấu Hình JSON",
                        lines=6,
                    )

            generate_btn = gr.Button(
                "🚀 Tạo Video Motion (SCAIL-2 14B + SAM 3.1 — Chuẩn Animaker.dev)",
                variant="primary",
                size="lg",
            )

        # RIGHT COLUMN: OUTPUTS
        with gr.Column(scale=5):
            output_video = gr.Video(
                label="🎬 Video SCAIL-2 14B Hoàn Chỉnh (libx264 CRF 19.0, yuv420p)",
                height=440,
                autoplay=True,
            )
            with gr.Row():
                preview_mask_video = gr.Video(
                    label="✂️ Video Mask Định Danh SAM 3.1 (SCAIL2ColoredMask)",
                    height=230,
                )
                status_box = gr.Textbox(
                    label="📊 Thông số Thực thi SCAIL-2 14B + SAM 3.1",
                    lines=8,
                    interactive=False,
                    value=(
                        "Sẵn sàng!\n"
                        "• Kiến trúc đang chạy: Wan 2.1 14B SCAIL-2 + SAM 3.1 Multiplex + WanContextWindowsManual(81,29) + DPO LoRA (1.0) + LightX2V 6-Step (1.0) + pose_strength=0.8.\n"
                        "• Hỗ trợ 3 nguồn GPU miễn phí: ZeroGPU H200 70GB, Kaggle 2x T4 32GB (30h/tuần Free qua Cloudflare Tunnel), và Modal.com ($30/tháng có Khóa tự ngắt $28.00)."
                    ),
                )

    modal_budget_cap_input.change(
        fn=format_budget_badge,
        inputs=[modal_budget_cap_input, modal_manual_offset_input],
        outputs=[modal_budget_status_box],
        queue=False,
    )
    modal_manual_offset_input.change(
        fn=format_budget_badge,
        inputs=[modal_budget_cap_input, modal_manual_offset_input],
        outputs=[modal_budget_status_box],
        queue=False,
    )

    kaggle_start_btn.click(
        fn=auto_start_kaggle_gpu_worker,
        inputs=[tunnel_url_input],
        outputs=[tunnel_url_input, status_box],
        api_name="start_kaggle_worker",
    )
    kaggle_stop_btn.click(
        fn=auto_stop_kaggle_gpu_worker,
        inputs=[tunnel_url_input],
        outputs=[status_box],
        api_name="stop_kaggle_worker",
    )
    tunnel_url_input.submit(
        fn=save_tunnel_url,
        inputs=[tunnel_url_input],
        outputs=[tunnel_url_input],
        api_name="register_kaggle_tunnel",
    )

    modal_deploy_btn.click(
        fn=deploy_modal_worker_one_click,
        inputs=[
            modal_token_id_input,
            modal_token_secret_input,
            modal_gpu_input,
            modal_budget_cap_input,
            modal_manual_offset_input,
        ],
        outputs=[status_box, modal_budget_status_box],
        api_name="deploy_modal_worker",
    )

    runpod_check_btn.click(
        fn=check_runpod_endpoint_status,
        inputs=[runpod_api_key_input, runpod_endpoint_id_input],
        outputs=[status_box],
        api_name="check_runpod_endpoint",
    )

    _config_ui_fields = [
        animaker_mode_input,
        prompt_input,
        negative_prompt_input,
        resolution_input,
        fps_input,
        enable_fps_2x_input,
        start_sec_input,
        duration_sec_input,
        steps_input,
        lazycache_threshold_input,
        color_match_strength_input,
        sam3_video_prompt_input,
        sam3_image_prompt_input,
        sam3_max_objects_input,
        turbo_mode_input,
        distill_lora_input,
        dpo_lora_input,
        pose_strength_input,
        cfg_input,
        flow_shift_input,
        seed_input,
        randomize_seed_input,
        keep_audio_input,
    ]
    import_json_btn.click(
        fn=import_studio_config_json,
        inputs=[import_json_file, preset_dropdown],
        outputs=_config_ui_fields + [config_json_preview, status_box],
        api_name="import_config_json",
    )
    export_json_btn.click(
        fn=export_studio_config_json,
        inputs=_config_ui_fields,
        outputs=[export_json_file, config_json_preview, status_box],
        api_name="export_config_json",
    )

    generate_btn.click(
        fn=generate_scail2_studio,
        inputs=[
            ref_image_input,
            driving_video_input,
            animaker_mode_input,
            prompt_input,
            negative_prompt_input,
            resolution_input,
            sam3_video_prompt_input,
            sam3_image_prompt_input,
            sam3_max_objects_input,
            start_sec_input,
            duration_sec_input,
            fps_input,
            enable_fps_2x_input,
            turbo_mode_input,
            steps_input,
            cfg_input,
            pose_strength_input,
            flow_shift_input,
            distill_lora_input,
            dpo_lora_input,
            lazycache_threshold_input,
            color_match_strength_input,
            seed_input,
            randomize_seed_input,
            keep_audio_input,
            compute_backend_input,
            tunnel_url_input,
            kaggle_auto_shutdown_input,
            modal_token_id_input,
            modal_token_secret_input,
            modal_gpu_input,
            modal_budget_cap_input,
            modal_manual_offset_input,
            runpod_api_key_input,
            runpod_endpoint_id_input,
        ],
        outputs=[output_video, preview_mask_video, status_box, seed_input, modal_budget_status_box],
        api_name="generate_motion",
    )

if __name__ == "__main__":
    _port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    _share = (os.environ.get("GRADIO_SHARE", "0") == "1") and not bool(os.environ.get("SPACE_ID"))
    demo.queue(max_size=32, default_concurrency_limit=1).launch(
        server_name="0.0.0.0",
        server_port=_port,
        share=_share,
        show_error=True,
    )
