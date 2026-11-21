import datetime
import io
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import modal
import numpy as np

APP_NAME = "wan-motion-studio-worker"
LEDGER_PATH = Path("/cache/hf/modal_monthly_budget_ledger.json")

CONSERVATIVE_GPU_RATE_PER_SEC: Dict[str, float] = {
    "T4": 0.00025,
    "L4": 0.00032,
    "A10G": 0.00042,
    "L40S": 0.00070,
    "A100-80GB": 0.00090,
    "H100": 0.00135,
}
OVERHEAD_BUFFER_SECONDS = 22.0

app = modal.App(APP_NAME)

weights_volume = modal.Volume.from_name("wan-vace-weights-cache", create_if_missing=True)

scail2_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.4.0",
        "torchvision>=0.19.0",
        "torchsde",
        "einops",
        "transformers>=4.50.3",
        "tokenizers>=0.13.3",
        "sentencepiece",
        "safetensors>=0.4.2",
        "aiohttp>=3.11.8",
        "yarl>=1.18.0",
        "pyyaml",
        "Pillow>=10.1.0",
        "scipy",
        "tqdm",
        "psutil",
        "alembic",
        "SQLAlchemy>=2.0.0",
        "filelock",
        "av",
        "comfy-aimdo==0.6.0",
        "comfy-kitchen==0.2.41",
        "simpleeval>=1.0.0",
        "blake3",
        "kornia",
        "spandrel",
        "pydantic~=2.0",
        "pydantic-settings~=2.0",
        "huggingface_hub[hf_transfer]>=0.28.0",
        "opencv-python-headless",
        "imageio",
        "imageio-ffmpeg",
        "numpy>=1.25.0",
    )
    .env(
        {
            "HF_HOME": "/cache/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
        }
    )
)


def _current_month_key() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m")


def _read_volume_ledger() -> Dict[str, Any]:
    weights_volume.reload()
    month_key = _current_month_key()
    if LEDGER_PATH.exists():
        try:
            data = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
            if data.get("month") == month_key:
                return data
        except Exception:
            pass
    return {
        "month": month_key,
        "spent_usd": 0.0,
        "total_seconds": 0.0,
        "runs": 0,
    }


def _write_volume_ledger(data: Dict[str, Any]) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    weights_volume.commit()


@app.function(
    image=scail2_image,
    gpu="L40S",
    volumes={"/cache/hf": weights_volume},
    timeout=1200,
    scaledown_window=15,
)
def generate_scail2_modal(
    ref_image_png_bytes: bytes,
    pose_video_jpeg_frames: List[bytes],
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
    gpu_tier_code: str = "L40S",
    budget_cap_usd: float = 28.0,
    manual_offset_usd: float = 0.0,
) -> Dict[str, Any]:
    """
    Runs SCAIL-2 14B + SAM 3.1 on Modal Serverless GPU with $28.00/month hard budget cap.
    """
    import PIL.Image
    import torch
    from scail2_engine import run_scail2_comfy_pipeline_on_gpu

    t_start = time.time()
    ledger = _read_volume_ledger()
    rate = CONSERVATIVE_GPU_RATE_PER_SEC.get(gpu_tier_code, 0.00070)
    est_run_cost = 75.0 * rate
    effective_spent = float(ledger.get("spent_usd", 0.0)) + max(0.0, float(manual_offset_usd))
    cap = min(29.5, max(1.0, float(budget_cap_usd)))

    if effective_spent + est_run_cost >= cap:
        return {
            "budget_exceeded": True,
            "month": ledger["month"],
            "spent_usd": effective_spent,
            "cap_usd": cap,
            "runs": int(ledger.get("runs", 0)),
            "message": (
                f"🛡️ ĐÃ TỰ ĐỘNG NGẮT MODAL ĐỂ BẢO VỆ THẺ: Tổng chi phí tháng {ledger['month']} "
                f"đã đạt ${effective_spent:.3f} / ${cap:.2f} (chừa lại ${30.0 - effective_spent:.2f} dự phòng trong gói $30 Free)."
            ),
        }

    ref_pil = PIL.Image.open(io.BytesIO(ref_image_png_bytes)).convert("RGB")
    ref_np = (np.array(ref_pil, dtype=np.float32) / 255.0)[None, ...]

    pose_list = []
    for b in pose_video_jpeg_frames:
        im = PIL.Image.open(io.BytesIO(b)).convert("RGB")
        pose_list.append(np.array(im, dtype=np.float32) / 255.0)
    pose_np = np.stack(pose_list, axis=0)

    out_uint8, mask_uint8 = run_scail2_comfy_pipeline_on_gpu(
        ref_image_np=ref_np,
        pose_video_np=pose_np,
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
    )
    weights_volume.commit()

    gpu_name = torch.cuda.get_device_name(0)
    actual_elapsed = time.time() - t_start
    billed_seconds = actual_elapsed + OVERHEAD_BUFFER_SECONDS
    run_cost_usd = billed_seconds * rate

    ledger["spent_usd"] = round(float(ledger.get("spent_usd", 0.0)) + run_cost_usd, 5)
    ledger["total_seconds"] = round(float(ledger.get("total_seconds", 0.0)) + billed_seconds, 2)
    ledger["runs"] = int(ledger.get("runs", 0)) + 1
    _write_volume_ledger(ledger)

    return {
        "budget_exceeded": False,
        "output_frames_uint8": out_uint8,
        "mask_frames_uint8": mask_uint8,
        "gpu_name": gpu_name,
        "month": ledger["month"],
        "run_cost_usd": run_cost_usd,
        "spent_usd": ledger["spent_usd"] + max(0.0, float(manual_offset_usd)),
        "cap_usd": cap,
        "runs": ledger["runs"],
    }
