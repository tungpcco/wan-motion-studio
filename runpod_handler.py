import base64
import io
import os
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import PIL.Image
import runpod
import torch

from scail2_engine import (
    COMFY_ROOT,
    SCAIL2_MODELS,
    cleanup_old_temp_files,
    decode_mp4_bytes_to_frames_uint8,
    encode_frames_uint8_to_mp4_bytes,
    encode_scail2_video_on_cpu,
    interpolate_frames_2x,
    match_video_color_to_reference,
    prepare_scail2_inputs_on_cpu,
    run_scail2_comfy_pipeline_on_gpu,
    setup_scail2_on_cpu,
)


def _strip_data_uri_prefix(b64_str: str) -> str:
    s = (b64_str or "").strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    return s


def _download_url_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(
        url.strip(),
        headers={"User-Agent": "WanMotionStudio-RunPodWorker/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _load_ref_image(inp: Dict[str, Any]) -> PIL.Image.Image:
    b64_val = inp.get("ref_image_png_b64") or inp.get("ref_image_b64")
    if b64_val:
        raw = base64.b64decode(_strip_data_uri_prefix(str(b64_val)))
        return PIL.Image.open(io.BytesIO(raw)).convert("RGB")
    url_val = inp.get("ref_image_url")
    if url_val:
        raw = _download_url_bytes(str(url_val))
        return PIL.Image.open(io.BytesIO(raw)).convert("RGB")
    raise ValueError(
        "Missing reference image: provide 'ref_image_url', 'ref_image_b64', or 'ref_image_png_b64'."
    )


def _health_check_payload() -> Dict[str, Any]:
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if cuda_ok
        else 0.0
    )
    models_root = COMFY_ROOT / "models"
    ready_models = 0
    for _, _, category, target_name in SCAIL2_MODELS:
        p = models_root / category / target_name
        if p.exists() and p.stat().st_size > 1024:
            ready_models += 1
    return {
        "ok": True,
        "action": "health_check",
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "comfy_root": str(COMFY_ROOT),
        "hf_home": os.environ.get("HF_HOME", ""),
        "models_ready": ready_models,
        "models_total": len(SCAIL2_MODELS),
    }


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    """
    RunPod Serverless handler for Wan 2.1 14B SCAIL-2 + SAM 3.1.
    Supports both Gradio client payloads (pre-cropped pose_video_mp4_b64)
    and direct Postman/REST calls (ref_image_url/b64 + driving_video_url/mp4_b64).
    """
    t0 = time.time()
    inp = job.get("input") or {}
    if not isinstance(inp, dict):
        return {"ok": False, "error": "Invalid input: 'input' must be a JSON object."}

    if inp.get("action") == "health_check":
        return _health_check_payload()

    cleanup_old_temp_files()
    setup_scail2_on_cpu()

    # Default parameters tuned for 9:16 HD (704x1248)
    width = int(inp.get("width", 704))
    height = int(inp.get("height", 1248))
    target_fps = int(inp.get("target_fps", inp.get("fps", 24)))
    start_sec = float(inp.get("start_sec", 0.0))
    duration_sec = float(inp.get("duration_sec", 10.0))
    replace_mode = bool(inp.get("replace_mode", False))
    prompt = (str(inp.get("prompt", "一个女人在跳舞")) or "一个女人在跳舞").strip()
    negative_prompt = (str(inp.get("negative_prompt", "bad video")) or "bad video").strip()
    sam3_video_prompt = (str(inp.get("sam3_video_prompt", "person")) or "person").strip()
    sam3_image_prompt = (str(inp.get("sam3_image_prompt", "person")) or "person").strip()
    sam3_max_objects = max(1, int(inp.get("sam3_max_objects", 1)))
    turbo_mode = bool(inp.get("turbo_mode", True))
    steps = int(inp.get("steps", 8))
    cfg = float(inp.get("cfg", 1.0))
    pose_strength = float(inp.get("pose_strength", 0.80))
    flow_shift = float(inp.get("flow_shift", 5.0))
    distill_lora_strength = float(inp.get("distill_lora_strength", 0.85))
    dpo_lora_strength = float(inp.get("dpo_lora_strength", 1.0))
    lazycache_threshold = float(inp.get("lazycache_threshold", 0.15))
    color_match_strength = float(inp.get("color_match_strength", 0.35))
    enable_fps_2x = bool(inp.get("enable_fps_2x", False))
    seed = int(inp.get("seed", 42))
    if seed < 0:
        seed = int(np.random.randint(1, 2_147_483_647))

    ref_pil = _load_ref_image(inp)

    temp_driving_path: Optional[str] = None
    temp_out_files: List[str] = []
    try:
        driving_url = inp.get("driving_video_url")
        driving_b64 = inp.get("driving_video_mp4_b64") or inp.get("driving_video_b64")
        pose_mp4_b64 = inp.get("pose_video_mp4_b64")
        pose_jpegs_b64 = inp.get("pose_video_jpegs_b64") or inp.get("pose_frames_b64")

        is_raw_driving_mode = bool(driving_url or driving_b64)
        if is_raw_driving_mode:
            if driving_b64:
                vid_bytes = base64.b64decode(_strip_data_uri_prefix(str(driving_b64)))
            else:
                vid_bytes = _download_url_bytes(str(driving_url), timeout=180)
            fd, temp_driving_path = tempfile.mkstemp(suffix=".mp4", prefix="rp_driving_")
            os.close(fd)
            Path(temp_driving_path).write_bytes(vid_bytes)

            ref_np, pose_np, num_frames, actual_duration, width, height = prepare_scail2_inputs_on_cpu(
                ref_image=ref_pil,
                driving_video_path=temp_driving_path,
                start_sec=start_sec,
                duration_sec=duration_sec,
                target_w=width,
                target_h=height,
                target_fps=target_fps,
            )
        elif pose_mp4_b64:
            pose_bytes = base64.b64decode(_strip_data_uri_prefix(str(pose_mp4_b64)))
            pose_uint8 = decode_mp4_bytes_to_frames_uint8(pose_bytes)
            pose_np = pose_uint8.astype(np.float32) / 255.0
            ref_np = (np.array(ref_pil, dtype=np.float32) / 255.0)[None, ...]
            num_frames = int(pose_np.shape[0])
            height, width = int(pose_np.shape[1]), int(pose_np.shape[2])
            actual_duration = max(0.5, (num_frames - 1) / float(max(1, target_fps)))
        elif pose_jpegs_b64:
            pose_list: List[np.ndarray] = []
            for b in pose_jpegs_b64:
                raw_j = base64.b64decode(_strip_data_uri_prefix(str(b)))
                im = PIL.Image.open(io.BytesIO(raw_j)).convert("RGB")
                pose_list.append(np.array(im, dtype=np.float32) / 255.0)
            pose_np = np.stack(pose_list, axis=0)
            ref_np = (np.array(ref_pil, dtype=np.float32) / 255.0)[None, ...]
            num_frames = int(pose_np.shape[0])
            height, width = int(pose_np.shape[1]), int(pose_np.shape[2])
            actual_duration = max(0.5, (num_frames - 1) / float(max(1, target_fps)))
        else:
            raise ValueError(
                "Missing driving video: provide 'driving_video_url', 'driving_video_mp4_b64', or 'pose_video_mp4_b64'."
            )

        out_uint8, mask_uint8 = run_scail2_comfy_pipeline_on_gpu(
            ref_image_np=ref_np,
            pose_video_np=pose_np,
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_frames=num_frames,
            replace_mode=replace_mode,
            sam3_video_prompt=sam3_video_prompt,
            sam3_image_prompt=sam3_image_prompt,
            sam3_max_objects=sam3_max_objects,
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

        if color_match_strength > 0.0 and out_uint8 is not None:
            ref_color_u8 = (
                np.clip(pose_np[0] if replace_mode else ref_np[0], 0.0, 1.0) * 255.0
            ).round().astype(np.uint8)
            out_uint8 = match_video_color_to_reference(
                out_uint8,
                ref_color_u8,
                strength=color_match_strength,
            )

        out_fps = target_fps
        if enable_fps_2x and out_uint8 is not None and out_uint8.shape[0] >= 2:
            out_uint8 = interpolate_frames_2x(out_uint8)
            out_fps = target_fps * 2

        # If called directly via Postman/REST with raw driving video, optionally upscale + mux original audio
        keep_audio = bool(inp.get("keep_audio", True))
        hd_upscale = bool(inp.get("hd_upscale_sharpen", True))
        if is_raw_driving_mode and (keep_audio or hd_upscale):
            final_mp4_path = encode_scail2_video_on_cpu(
                frames_uint8=out_uint8,
                fps=out_fps,
                driving_video_path=temp_driving_path,
                start_sec=start_sec,
                duration_sec=actual_duration,
                keep_audio=keep_audio,
                hd_upscale_sharpen=hd_upscale,
                prefix="RunPod_SCAIL2",
            )
            temp_out_files.append(final_mp4_path)
            out_mp4_bytes = Path(final_mp4_path).read_bytes()
        else:
            out_mp4_bytes = encode_frames_uint8_to_mp4_bytes(out_uint8, fps=out_fps, crf=16)

        mask_mp4_bytes = encode_frames_uint8_to_mp4_bytes(mask_uint8, fps=target_fps, crf=18)

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        return {
            "ok": True,
            "output_video_mp4_b64": base64.b64encode(out_mp4_bytes).decode("ascii"),
            "mask_video_mp4_b64": base64.b64encode(mask_mp4_bytes).decode("ascii"),
            "gpu_name": gpu_name,
            "width": int(out_uint8.shape[2]),
            "height": int(out_uint8.shape[1]),
            "num_frames": int(out_uint8.shape[0]),
            "fps": out_fps,
            "seed": seed,
            "elapsed_sec": round(time.time() - t0, 2),
        }
    finally:
        if temp_driving_path and os.path.exists(temp_driving_path):
            try:
                os.remove(temp_driving_path)
            except OSError:
                pass
        for p in temp_out_files:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
