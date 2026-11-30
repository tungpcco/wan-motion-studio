import importlib.util
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import PIL.Image
import torch


def _resolve_comfy_and_cache_paths() -> Tuple[Path, Optional[Path]]:
    """
    Resolves ComfyUI root and Hugging Face cache paths.
    Priority:
      1. Explicit RUNPOD_VOLUME_PATH, /runpod-volume (Serverless), or /workspace (RunPod Pod) if writable.
      2. Explicit COMFY_ROOT env var.
      3. Pre-cloned /opt/ComfyUI baked into Docker image.
      4. Fallback to /tmp/ComfyUI.
    """
    candidates: List[str] = []
    vol_env = os.environ.get("RUNPOD_VOLUME_PATH", "").strip()
    if vol_env:
        candidates.append(vol_env)
    candidates.extend(["/runpod-volume", "/workspace"])

    for cand in candidates:
        vol_path = Path(cand)
        if vol_path.exists() and os.access(str(vol_path), os.W_OK):
            hf_cache = vol_path / "hf_cache"
            hf_cache.mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = str(hf_cache)
            torch_hub_dir = hf_cache / "torch_hub"
            torch_hub_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("TORCH_HOME", str(torch_hub_dir))
            comfy_env = os.environ.get("COMFY_ROOT", "").strip()
            comfy_root = Path(comfy_env) if comfy_env else (vol_path / "ComfyUI")
            return comfy_root, hf_cache

    comfy_env = os.environ.get("COMFY_ROOT", "").strip()
    if comfy_env:
        return Path(comfy_env), None

    opt_comfy = Path("/opt/ComfyUI")
    if (opt_comfy / "nodes.py").exists() and os.access(str(opt_comfy), os.W_OK):
        return opt_comfy, None

    return Path("/tmp/ComfyUI"), None


COMFY_ROOT, _RESOLVED_HF_CACHE = _resolve_comfy_and_cache_paths()

from huggingface_hub import hf_hub_download

_SETUP_LOCK = threading.Lock()
_SETUP_DONE = False
_SAGE_ATTENTION_ACTIVE = False

_WORKER_CACHE: Dict[str, Any] = {}


def is_sage_attention_active() -> bool:
    """Returns True if SageAttention was detected and enabled in ComfyUI."""
    return bool(_SAGE_ATTENTION_ACTIVE)


def _enable_sage_attention_if_available() -> bool:
    """
    Enables ComfyUI SageAttention before comfy attention modules are imported
    when sageattention is installed and CUDA is available.
    """
    global _SAGE_ATTENTION_ACTIVE
    if _SAGE_ATTENTION_ACTIVE:
        return True
    if not torch.cuda.is_available():
        return False
    if importlib.util.find_spec("sageattention") is None:
        return False
    try:
        import comfy.cli_args

        comfy.cli_args.args.use_sage_attention = True
        _SAGE_ATTENTION_ACTIVE = True
        print("[SCAIL2-OPT] SageAttention ENABLED (use_sage_attention=True).", flush=True)
        return True
    except BaseException as exc:
        print(f"[SCAIL2-OPT] SageAttention check skipped: {exc}", flush=True)
        return False


def cleanup_old_temp_files(max_age_sec: int = 1800) -> int:
    """
    Removes expired Stage 1 .npz caches and old rendered .mp4 outputs in temp dir
    so long-lived Serverless containers never run out of /tmp disk space.
    """
    now = time.time()
    removed = 0
    tmp_dir = Path(tempfile.gettempdir())
    for p in tmp_dir.glob("scail2_stage1_*.npz"):
        try:
            if now - p.stat().st_mtime > max_age_sec:
                p.unlink(missing_ok=True)
                removed += 1
        except Exception:
            pass
    out_dir = tmp_dir / "scail2_outputs"
    if out_dir.exists():
        for p in out_dir.glob("*"):
            try:
                if p.is_file() and (now - p.stat().st_mtime > max_age_sec):
                    p.unlink(missing_ok=True)
                    removed += 1
            except Exception:
                pass
    return removed

# Exact 7 official SCAIL-2 + SAM 3.1 models from Comfy-Org & Kijai (matching rh_dump.json)
SCAIL2_MODELS = [
    (
        "Comfy-Org/SCAIL-2",
        "diffusion_models/wan2.1_14B_SCAIL_2_fp8_scaled.safetensors",
        "diffusion_models",
        "wan2.1_14B_SCAIL_2_fp8_scaled.safetensors",
    ),
    (
        "Comfy-Org/SCAIL-2",
        "loras/wan2.1_SCAIL_2_DPO_lora_bf16.safetensors",
        "loras",
        "wan2.1_SCAIL_2_DPO_lora_bf16.safetensors",
    ),
    (
        "Kijai/WanVideo_comfy",
        "Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank128_bf16.safetensors",
        "loras",
        "lightx2v_I2V_14B_480p_cfg_step_distill_rank128_bf16.safetensors",
    ),
    (
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        "split_files/vae/wan_2.1_vae.safetensors",
        "vae",
        "wan_2.1_vae.safetensors",
    ),
    (
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "text_encoders",
        "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    ),
    (
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        "split_files/clip_vision/clip_vision_h.safetensors",
        "clip_vision",
        "clip_vision_h.safetensors",
    ),
    (
        "Comfy-Org/sam3.1",
        "checkpoints/sam3.1_multiplex_fp16.safetensors",
        "checkpoints",
        "sam3.1_multiplex_fp16.safetensors",
    ),
]


def setup_scail2_on_cpu() -> None:
    """
    Clones official ComfyUI (which natively includes PR#14373 SCAIL-2 + SAM3.1 + WanContextWindowsManual)
    and downloads all 7 official SCAIL-2 + SAM3.1 models on the CPU host (0 GPU seconds).
    """
    global _SETUP_DONE
    if _SETUP_DONE:
        return
    with _SETUP_LOCK:
        if _SETUP_DONE:
            return
        cleanup_old_temp_files()
        t0 = time.time()
        opt_comfy = Path("/opt/ComfyUI")
        if not (COMFY_ROOT / "nodes.py").exists():
            if COMFY_ROOT != opt_comfy and (opt_comfy / "nodes.py").exists():
                print(f"[SCAIL2-CPU] Copying pre-cloned ComfyUI from {opt_comfy} -> {COMFY_ROOT}...", flush=True)
                if COMFY_ROOT.exists():
                    shutil.rmtree(COMFY_ROOT, ignore_errors=True)
                shutil.copytree(opt_comfy, COMFY_ROOT, symlinks=True)
            else:
                print(f"[SCAIL2-CPU] Cloning official comfyanonymous/ComfyUI master -> {COMFY_ROOT}...", flush=True)
                if COMFY_ROOT.exists():
                    shutil.rmtree(COMFY_ROOT, ignore_errors=True)
                subprocess.run(
                    [
                        "git",
                        "clone",
                        "--depth",
                        "1",
                        "https://github.com/comfyanonymous/ComfyUI.git",
                        str(COMFY_ROOT),
                    ],
                    check=True,
                )

        models_root = COMFY_ROOT / "models"
        for repo_id, repo_file, category, target_name in SCAIL2_MODELS:
            target_dir = models_root / category
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / target_name
            if target_path.exists() and target_path.stat().st_size > 1024:
                continue
            print(f"[SCAIL2-CPU] Downloading {repo_id}/{repo_file} -> {target_path}...", flush=True)
            cached_file = hf_hub_download(repo_id=repo_id, filename=repo_file)
            if target_path.exists() or target_path.is_symlink():
                target_path.unlink()
            try:
                os.symlink(cached_file, target_path)
            except OSError:
                shutil.copy2(cached_file, target_path)

        _SETUP_DONE = True
        print(f"[SCAIL2-CPU] All 7 SCAIL-2 14B + SAM 3.1 models ready in {time.time() - t0:.1f}s!", flush=True)


def snap_scail_dim(val: int) -> int:
    return max(256, (int(val) // 32) * 32)


def snap_wan_frames(raw_frames: int, max_frames: int = 361) -> int:
    k = max(4, round((raw_frames - 1) / 4))
    return min(max_frames, max(17, 4 * k + 1))


def resize_and_center_crop_rgb(frame_rgb: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    scale = max(target_w / max(w, 1), target_h / max(h, 1))
    new_w = max(target_w, int(round(w * scale)))
    new_h = max(target_h, int(round(h * scale)))
    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    top = max(0, (new_h - target_h) // 2)
    left = max(0, (new_w - target_w) // 2)
    return resized[top : top + target_h, left : left + target_w]


def get_video_duration_sec(video_path: str) -> float:
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        res = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                video_path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            d = float(res.stdout.strip())
            if d > 0.1:
                return d
        except Exception:
            pass
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        fc = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        if fc > 0 and fps > 0:
            return float(fc / fps)
    return 5.0


def prepare_scail2_inputs_on_cpu(
    ref_image: PIL.Image.Image,
    driving_video_path: str,
    start_sec: float,
    duration_sec: float,
    target_w: int,
    target_h: int,
    target_fps: int = 24,
) -> Tuple[np.ndarray, np.ndarray, int, float, int, int]:
    """
    Matching ImageResizeKJv2 [512, 896, 'lanczos', 'crop', '0, 0, 0', 'center', 16, 'cpu']
    and VHS_LoadVideo force_rate=24 from rh_dump.json.
    """
    target_w = snap_scail_dim(target_w)
    target_h = snap_scail_dim(target_h)

    src_duration = get_video_duration_sec(driving_video_path)
    start_sec = max(0.0, min(float(start_sec), max(0.0, src_duration - 0.5)))
    if float(duration_sec) <= 0.0:
        eff_duration = min(15.0, max(1.0, src_duration - start_sec))
    else:
        eff_duration = min(float(duration_sec), max(1.0, src_duration - start_sec))

    desired_raw_frames = int(round(eff_duration * target_fps)) + 1
    num_frames = snap_wan_frames(desired_raw_frames, max_frames=361)
    actual_duration = (num_frames - 1) / float(target_fps)

    ffmpeg_bin = shutil.which("ffmpeg")
    pose_video_np = None
    if ffmpeg_bin:
        vf_str = (
            f"fps={target_fps},"
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={target_w}:{target_h}"
        )
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{eff_duration + 0.5:.3f}",
            "-i",
            driving_video_path,
            "-vf",
            vf_str,
            "-frames:v",
            str(num_frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        frame_bytes = target_h * target_w * 3
        n_got = len(res.stdout) // frame_bytes
        if n_got > 0:
            arr = np.frombuffer(res.stdout[: n_got * frame_bytes], dtype=np.uint8).reshape(
                n_got, target_h, target_w, 3
            )
            if n_got < num_frames:
                pad = np.repeat(arr[-1:], num_frames - n_got, axis=0)
                arr = np.concatenate([arr, pad], axis=0)
            else:
                arr = arr[:num_frames]
            pose_video_np = arr.astype(np.float32) / 255.0

    if pose_video_np is None:
        cap = cv2.VideoCapture(driving_video_path)
        if not cap.isOpened():
            raise RuntimeError("Không thể đọc file Video chuyển động mẫu.")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        frames_list: List[np.ndarray] = []
        for idx in range(num_frames):
            t_sec = start_sec + (idx / float(target_fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(t_sec * src_fps))))
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                if frames_list:
                    frames_list.append(frames_list[-1].copy())
                    continue
                cap.release()
                raise RuntimeError("Không trích xuất được khung hình từ Video chuyển động mẫu.")
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            cropped = resize_and_center_crop_rgb(frame_rgb, target_h, target_w)
            frames_list.append(cropped.astype(np.float32) / 255.0)
        cap.release()
        pose_video_np = np.stack(frames_list, axis=0)

    ref_rgb = np.array(ref_image.convert("RGB"), dtype=np.uint8)
    ref_cropped = resize_and_center_crop_rgb(ref_rgb, target_h, target_w)
    ref_image_np = (ref_cropped.astype(np.float32) / 255.0)[None, ...]

    return ref_image_np, pose_video_np, num_frames, actual_duration, target_w, target_h


def run_stage1_sam3_and_text_on_gpu(
    ref_image_np: np.ndarray,
    pose_video_np: np.ndarray,
    prompt: str,
    negative_prompt: str,
    replace_mode: bool,
    sam3_video_prompt: str,
    sam3_image_prompt: str,
    sam3_max_objects: int,
) -> Dict[str, Any]:
    """
    Matches Nodes 85, 86, 87, 91, 104, 275, 75, 76, 9, 3, 4 of rh_dump.json:
    - SAM3_VideoTrack [0.5, 1, 2] (threshold=0.5, max_objects=1, detect_interval=2)
    - SCAIL2ColoredMask ['', 'left_to_right', replace_mode]
    - CLIPVisionEncode ['none']
    - CLIPTextEncode positive ('一个女人在跳舞') & negative ('bad video')
    """
    setup_scail2_on_cpu()
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))
    _enable_sage_attention_if_available()

    import hashlib
    import comfy.model_management as mm
    import nodes
    from comfy_extras.nodes_sam3 import SAM3_VideoTrack
    from comfy_extras.nodes_scail import SCAIL2ColoredMask

    ref_image_tensor = torch.from_numpy(ref_image_np).float()
    pose_video_tensor = torch.from_numpy(pose_video_np).float()

    h_hasher = hashlib.blake2b(digest_size=8)
    h_hasher.update(ref_image_np[::4, ::16, ::16].tobytes())
    h_hasher.update(pose_video_np[0, ::16, ::16].tobytes())
    h_hasher.update(pose_video_np[len(pose_video_np) // 2, ::16, ::16].tobytes())
    h_hasher.update(pose_video_np[-1, ::16, ::16].tobytes())
    h_hasher.update(
        f"{prompt}|{negative_prompt}|{sam3_video_prompt}|{sam3_image_prompt}|{sam3_max_objects}|{int(bool(replace_mode))}".encode(
            "utf-8"
        )
    )
    content_hash = h_hasher.hexdigest()
    cache_path = (
        Path(tempfile.gettempdir())
        / f"scail2_stage1_v3_{content_hash}_{pose_video_np.shape[0]}x{pose_video_np.shape[1]}x{pose_video_np.shape[2]}_{int(bool(replace_mode))}.npz"
    )
    if cache_path.exists():
        try:
            print(f"[SCAIL2-GPU-Stage1] Loading cached Stage 1 SAM 3.1 + CLIP + UMT5 from {cache_path}...", flush=True)
            z = np.load(str(cache_path))
            return {
                "pose_video_mask_np": z["pose_video_mask_np"],
                "reference_image_mask_np": z["reference_image_mask_np"],
                "sam3_mask_uint8": z["sam3_mask_uint8"],
                "clip_embeds_np": z["clip_embeds_np"],
                "pos_tensor_np": z["pos_tensor_np"],
                "neg_tensor_np": z["neg_tensor_np"],
            }
        except Exception:
            pass

    with torch.inference_mode():
        print(
            f"[SCAIL2-GPU-Stage1] Running SAM 3.1 VideoTrack [0.5, {sam3_max_objects}, 2] on {pose_video_tensor.shape[0]} frames...",
            flush=True,
        )
        sam3_model, sam3_clip, _ = nodes.CheckpointLoaderSimple().load_checkpoint(
            "sam3.1_multiplex_fp16.safetensors"
        )
        vid_text = (sam3_video_prompt or "person").strip()
        img_text = (sam3_image_prompt or "person").strip()
        vid_cond = nodes.CLIPTextEncode().encode(sam3_clip, vid_text)[0]
        img_cond = nodes.CLIPTextEncode().encode(sam3_clip, img_text)[0]

        # Node 85: SAM3_VideoTrack [0.5, 1, 2] on all frames (100% matching workflow 2124218722919862274)
        driving_track_data = SAM3_VideoTrack.execute(
            images=pose_video_tensor,
            model=sam3_model,
            initial_mask=None,
            conditioning=vid_cond,
            detection_threshold=0.5,
            max_objects=max(1, int(sam3_max_objects)),
            detect_interval=2,
        )[0]

        # Node 91: SAM3_VideoTrack [0.5, 1, 2]
        ref_track_data = SAM3_VideoTrack.execute(
            images=ref_image_tensor,
            model=sam3_model,
            initial_mask=None,
            conditioning=img_cond,
            detection_threshold=0.5,
            max_objects=max(1, int(sam3_max_objects)),
            detect_interval=2,
        )[0]

        # Node 104: SCAIL2ColoredMask ['', 'left_to_right', replace_mode]
        colored_out = SCAIL2ColoredMask.execute(
            driving_track_data=driving_track_data,
            ref_track_data=ref_track_data,
            object_indices="",
            sort_by="left_to_right",
            replacement_mode=bool(replace_mode),
        )
        pose_video_mask_cpu = colored_out[0].detach().cpu()
        reference_image_mask_cpu = colored_out[1].detach().cpu()

        sam3_mask_uint8 = (
            torch.clamp(pose_video_mask_cpu, 0.0, 1.0).numpy() * 255.0
        ).astype(np.uint8)

        del sam3_model, sam3_clip, vid_cond, img_cond, driving_track_data, ref_track_data
        mm.unload_all_models()
        mm.cleanup_models()
        mm.soft_empty_cache()

        print("[SCAIL2-GPU-Stage1] Encoding CLIP Vision H & UMT5-XXL Prompt...", flush=True)
        clip_vision = nodes.CLIPVisionLoader().load_clip("clip_vision_h.safetensors")[0]
        clip_vision_output = nodes.CLIPVisionEncode().encode(clip_vision, ref_image_tensor, "none")[0]
        clip_embeds_cpu = clip_vision_output.penultimate_hidden_states.detach().cpu()
        del clip_vision, clip_vision_output
        mm.unload_all_models()
        mm.soft_empty_cache()

        clip = nodes.CLIPLoader().load_clip("umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan")[0]
        pos_cond = nodes.CLIPTextEncode().encode(clip, prompt or "一个女人在跳舞")[0]
        neg_cond = nodes.CLIPTextEncode().encode(clip, negative_prompt or "bad video")[0]
        pos_tensor_cpu = pos_cond[0][0].detach().cpu()
        neg_tensor_cpu = neg_cond[0][0].detach().cpu()
        del clip, pos_cond, neg_cond
        mm.unload_all_models()
        mm.cleanup_models()
        mm.soft_empty_cache()

    out_stage1 = {
        "pose_video_mask_np": pose_video_mask_cpu.numpy(),
        "reference_image_mask_np": reference_image_mask_cpu.numpy(),
        "sam3_mask_uint8": sam3_mask_uint8,
        "clip_embeds_np": clip_embeds_cpu.numpy(),
        "pos_tensor_np": pos_tensor_cpu.numpy(),
        "neg_tensor_np": neg_tensor_cpu.numpy(),
    }
    try:
        np.savez(str(cache_path), **out_stage1)
    except Exception:
        pass
    return out_stage1


def run_stage2_context_window_scail2_on_gpu(
    ref_image_np: np.ndarray,
    pose_video_np: np.ndarray,
    stage1_data: Dict[str, Any],
    width: int,
    height: int,
    replace_mode: bool,
    pose_strength: float,
    turbo_mode: bool,
    steps: int,
    cfg: float,
    flow_shift: float,
    distill_lora_strength: float,
    dpo_lora_strength: float,
    seed: int,
    num_frames: int = 241,
    lazycache_threshold: float = 0.0,
) -> np.ndarray:
    """
    Matches Nodes 74, 241, 11, 95, 329, 335, 331, 351 of rh_dump.json:
    - WanContextWindowsManual [81, 29, 'standard_static', 4, False, 'overlap-linear', True, False, False]
    - WanSCAILToVideo [width, height, total_frames, 1, pose_strength=0.8, 0, 1, 0, 5, replace_mode]
    - KSampler [seed, 'fixed', steps=6, cfg=1.0, 'euler', 'simple', 1.0]
    - VAEDecodeTiled [768, 64, 4096, 4]
    """
    setup_scail2_on_cpu()
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))
    _enable_sage_attention_if_available()

    import comfy.clip_vision
    import comfy.model_management as mm
    import nodes
    from comfy_extras.nodes_context_windows import WanContextWindowsManualNode
    from comfy_extras.nodes_model_advanced import ModelSamplingSD3
    from comfy_extras.nodes_scail import WanSCAILToVideo

    ref_image_tensor = torch.from_numpy(ref_image_np).float()
    pose_video_tensor = torch.from_numpy(pose_video_np).float()
    pose_video_mask = torch.from_numpy(stage1_data["pose_video_mask_np"]).float()
    reference_image_mask = torch.from_numpy(stage1_data["reference_image_mask_np"]).float()
    total_frames = int(pose_video_tensor.shape[0])

    clip_vision_output = comfy.clip_vision.Output()
    clip_vision_output.penultimate_hidden_states = torch.from_numpy(stage1_data["clip_embeds_np"]).float()

    base_positive = [[torch.from_numpy(stage1_data["pos_tensor_np"]).float(), {}]]
    base_negative = [[torch.from_numpy(stage1_data["neg_tensor_np"]).float(), {}]]

    with torch.inference_mode():
        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if torch.cuda.is_available()
            else 0.0
        )
        is_ultra_low_vram_gpu = torch.cuda.is_available() and vram_gb < 20.0
        is_24gb_class_gpu = torch.cuda.is_available() and 20.0 <= vram_gb < 26.5
        is_low_vram_gpu = torch.cuda.is_available() and vram_gb < 27.0
        is_medium_vram_gpu = torch.cuda.is_available() and 27.0 <= vram_gb < 40.0
        if is_low_vram_gpu:
            mm.EXTRA_RESERVED_VRAM = int(1.6 * (1024 ** 3))

        if "vae" not in _WORKER_CACHE:
            _WORKER_CACHE["vae"] = nodes.VAELoader().load_vae("wan_2.1_vae.safetensors")[0]
        vae = _WORKER_CACHE["vae"]

        # Node 335: WanSCAILToVideo [512, 896, length, 1, 0.8, 0, 1, 0, 5, replace_mode]
        scail_cond = WanSCAILToVideo.execute(
            positive=base_positive,
            negative=base_negative,
            vae=vae,
            width=int(width),
            height=int(height),
            length=total_frames,
            batch_size=1,
            pose_strength=float(pose_strength),
            pose_start=0.0,
            pose_end=1.0,
            video_frame_offset=0,
            previous_frame_count=5,
            replacement_mode=bool(replace_mode),
            reference_image=ref_image_tensor,
            clip_vision_output=clip_vision_output,
            pose_video=pose_video_tensor,
            pose_video_mask=pose_video_mask,
            reference_image_mask=reference_image_mask,
            previous_frames=None,
        )
        pos_c = scail_cond[0]
        neg_c = scail_cond[1]
        lat_c = scail_cond[2]
        if is_low_vram_gpu or is_medium_vram_gpu:
            _WORKER_CACHE.pop("vae", None)
            del vae
        mm.unload_all_models()
        mm.cleanup_models()
        mm.soft_empty_cache()

        cache_key = (
            bool(turbo_mode),
            round(float(distill_lora_strength), 3),
            round(float(dpo_lora_strength), 3),
            round(float(flow_shift), 2),
        )
        if _WORKER_CACHE.get("unet_key") != cache_key:
            print(f"[SCAIL2-GPU-Stage2] Loading Wan2.1 14B SCAIL-2 + LoRA {cache_key}...", flush=True)
            _WORKER_CACHE.pop("unet", None)
            mm.soft_empty_cache()
            unet = nodes.UNETLoader().load_unet("wan2.1_14B_SCAIL_2_fp8_scaled.safetensors", "default")[0]
            if is_low_vram_gpu and hasattr(unet, "is_dynamic") and unet.is_dynamic():
                unet = unet.clone(disable_dynamic=True)

            if float(dpo_lora_strength) > 0:
                unet = nodes.LoraLoaderModelOnly().load_lora_model_only(
                    unet,
                    "wan2.1_SCAIL_2_DPO_lora_bf16.safetensors",
                    float(dpo_lora_strength),
                )[0]

            if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                torch.backends.cuda.matmul.allow_fp16_accumulation = False

            if turbo_mode and float(distill_lora_strength) > 0:
                unet = nodes.LoraLoaderModelOnly().load_lora_model_only(
                    unet,
                    "lightx2v_I2V_14B_480p_cfg_step_distill_rank128_bf16.safetensors",
                    float(distill_lora_strength),
                )[0]

            if is_low_vram_gpu and unet.patches:
                has_dual_gpu = torch.cuda.device_count() >= 2
                dm_blocks_len = len(unet.model.diffusion_model.blocks)
                split_idx = 18 if has_dual_gpu else dm_blocks_len
                print(
                    f"[SCAIL2-GPU-Stage2] Pre-baking {len(unet.patches)} LoRA layers into FP8 weights once on GPU (dual_gpu={has_dual_gpu}, split_idx={split_idx})...",
                    flush=True,
                )
                t_bake = time.time()
                unet.weight_inplace_update = False
                for k in list(unet.patches.keys()):
                    m_target_dev = torch.device("cuda:0")
                    if has_dual_gpu and k.startswith("diffusion_model.blocks."):
                        try:
                            b_idx = int(k.split(".")[2])
                            if b_idx >= split_idx:
                                m_target_dev = torch.device("cuda:1")
                        except Exception:
                            pass
                    with torch.cuda.device(m_target_dev):
                        unet.patch_weight_to_device(k, device_to=m_target_dev, inplace_update=False)
                    unet.backup.pop(k, None)
                unet.patches.clear()
                unet.backup.clear()
                mm.soft_empty_cache()
                print(f"[SCAIL2-GPU-Stage2] Pre-baked LoRAs in {time.time() - t_bake:.1f}s!", flush=True)

            # Node 95: ModelSamplingSD3 [5]
            unet = ModelSamplingSD3().patch(unet, shift=float(flow_shift))[0]

            # Node 329: WanContextWindowsManual [81, 29] (81/29 on 32GB/48GB/80GB; 61/21 on 24GB HD; 33/9 on 16GB)
            has_dual_gpu = torch.cuda.device_count() >= 2
            is_hd_res = (int(width) * int(height)) >= (700 * 1200)
            if is_ultra_low_vram_gpu and not has_dual_gpu:
                ctx_len, ctx_ovl = 33, 9
            elif is_24gb_class_gpu and is_hd_res and not has_dual_gpu:
                ctx_len, ctx_ovl = 61, 21
            else:
                ctx_len, ctx_ovl = 81, 29
            unet = WanContextWindowsManualNode.execute(
                model=unet,
                context_length=ctx_len,
                context_overlap=ctx_ovl,
                context_schedule="standard_static",
                context_stride=4,
                closed_loop=False,
                fuse_method="overlap-linear",
                freenoise=True,
                retain_first_frame=False,
                split_conds_to_windows=False,
            )[0]

            # Dual-GPU Single-Thread Async Hardware Overlap across cuda:0 (blocks 0..17) + cuda:1 (blocks 18..39)
            if is_ultra_low_vram_gpu and torch.cuda.device_count() >= 2:
                import comfy.ldm.common_dit
                from comfy.ldm.wan.model import sinusoidal_embedding_1d

                if hasattr(unet, "is_dynamic") and unet.is_dynamic():
                    unet = unet.clone(disable_dynamic=True)
                dm = unet.model.diffusion_model
                split_idx = 18
                print(
                    f"[SCAIL2-DualGPU] Sharding {len(dm.blocks)} Transformer blocks across 2x GPUs with Async Hardware Overlap: "
                    f"blocks 0..{split_idx - 1} -> cuda:0, blocks {split_idx}..{len(dm.blocks) - 1} -> cuda:1",
                    flush=True,
                )
                for name, child in dm.named_children():
                    if name != "blocks":
                        with torch.cuda.device(torch.device("cuda:0")):
                            child.to(torch.device("cuda:0"))
                for idx_b, blk in enumerate(dm.blocks):
                    target_dev = torch.device("cuda:0") if idx_b < split_idx else torch.device("cuda:1")
                    with torch.cuda.device(target_dev):
                        blk.to(target_dev)
                    for m in blk.modules():
                        if hasattr(m, "comfy_cast_weights"):
                            m.comfy_cast_weights = True
                        m.to = lambda *a, _m=m, **kw: _m
                    if hasattr(blk, "ffn") and not getattr(blk.ffn, "_chunked_ffn", False):
                        orig_ffn_fwd = blk.ffn.forward

                        def _make_chunked_ffn(fn):
                            def _ffn_fwd(y):
                                if y.ndim == 3 and y.shape[1] > 8192:
                                    outs = [fn(y[:, i : i + 8192, :]) for i in range(0, y.shape[1], 8192)]
                                    return torch.cat(outs, dim=1)
                                return fn(y)

                            return _ffn_fwd

                        blk.ffn.forward = _make_chunked_ffn(orig_ffn_fwd)
                        blk.ffn._chunked_ffn = True

                def _to_cpu_tree(obj):
                    if isinstance(obj, torch.Tensor):
                        return obj.detach().cpu()
                    if isinstance(obj, dict):
                        return {k: _to_cpu_tree(v) for k, v in obj.items()}
                    if isinstance(obj, list):
                        return [_to_cpu_tree(v) for v in obj]
                    if isinstance(obj, tuple):
                        return tuple(_to_cpu_tree(v) for v in obj)
                    return obj

                def _prep_stage0_cuda0(call_item):
                    c_args, c_kwargs = call_item
                    x, timestep, context = c_args[0], c_args[1], c_args[2]
                    clip_fea = c_kwargs.get("clip_fea", None)
                    time_dim_concat = c_kwargs.get("time_dim_concat", None)
                    transformer_options = c_kwargs.get("transformer_options", {}).copy()
                    pose_latents = c_kwargs.get("pose_latents", None)
                    ref_mask_latents = c_kwargs.get("ref_mask_latents", None)
                    sam_latents = c_kwargs.get("sam_latents", None)
                    reference_latent = c_kwargs.get("reference_latent", None)
                    ref_mask_flag = c_kwargs.get("ref_mask_flag", None)

                    with torch.cuda.device(0):
                        x = x.to("cuda:0")
                        timestep = timestep.to("cuda:0")
                        context = context.to("cuda:0")
                        if clip_fea is not None:
                            clip_fea = clip_fea.to("cuda:0")
                        bs, c, t_orig, h_orig, w_orig = x.shape
                        x = comfy.ldm.common_dit.pad_to_patch_size(x, dm.patch_size)
                        if pose_latents is not None:
                            pose_latents = comfy.ldm.common_dit.pad_to_patch_size(pose_latents.to("cuda:0"), dm.patch_size)
                        if ref_mask_latents is not None:
                            ref_mask_latents = comfy.ldm.common_dit.pad_to_patch_size(ref_mask_latents.to("cuda:0"), dm.patch_size)
                        if sam_latents is not None:
                            sam_latents = comfy.ldm.common_dit.pad_to_patch_size(sam_latents.to("cuda:0"), dm.patch_size)
                        t_len = t_orig
                        if time_dim_concat is not None:
                            time_dim_concat = comfy.ldm.common_dit.pad_to_patch_size(time_dim_concat.to("cuda:0"), dm.patch_size)
                            x = torch.cat([x, time_dim_concat], dim=2)
                            t_len = x.shape[2]
                        if reference_latent is not None:
                            reference_latent = comfy.ldm.common_dit.pad_to_patch_size(reference_latent.to("cuda:0"), dm.patch_size)
                            t_len += reference_latent.shape[2]

                        freqs = dm.rope_encode(
                            t_len,
                            h_orig,
                            w_orig,
                            device=x.device,
                            dtype=x.dtype,
                            transformer_options=transformer_options,
                            pose_latents=pose_latents,
                            reference_latent=reference_latent,
                            ref_mask_flag=ref_mask_flag,
                        )

                        ref_t2 = reference_latent.shape[2] if reference_latent is not None else 0
                        if reference_latent is not None:
                            x = torch.cat((reference_latent, x), dim=2)
                            del reference_latent
                        x = dm.patch_embedding(x.float()).to(x.dtype)
                        if ref_mask_latents is not None:
                            x = x + dm.patch_embedding_mask(ref_mask_latents.float()).to(x.dtype)
                            del ref_mask_latents
                        grid_sizes = x.shape[2:]
                        transformer_options["grid_sizes"] = grid_sizes
                        x = x.flatten(2).transpose(1, 2)

                        scail_pose_seq_len = 0
                        if pose_latents is not None:
                            scail_x = dm.patch_embedding_pose(pose_latents.float()).to(x.dtype)
                            del pose_latents
                            if sam_latents is not None:
                                scail_x = scail_x + dm.patch_embedding_mask(sam_latents.float()).to(x.dtype)
                                del sam_latents
                            scail_x = scail_x.flatten(2).transpose(1, 2)
                            scail_pose_seq_len = scail_x.shape[1]
                            x = torch.cat([x, scail_x], dim=1)
                            del scail_x

                        e = dm.time_embedding(sinusoidal_embedding_1d(dm.freq_dim, timestep.flatten()).to(dtype=x[0].dtype))
                        e = e.reshape(timestep.shape[0], -1, e.shape[-1])
                        e0 = dm.time_projection(e).unflatten(2, (6, dm.dim))

                        context_emb = dm.text_embedding(context)
                        context_img_len = None
                        if clip_fea is not None:
                            if dm.img_emb is not None:
                                context_clip = dm.img_emb(clip_fea)
                                context_emb = torch.cat([context_clip, context_emb], dim=1)
                            context_img_len = clip_fea.shape[-2]

                        transformer_options["total_blocks"] = len(dm.blocks)
                        transformer_options["block_type"] = "double"
                        return (
                            x,
                            e,
                            e0,
                            freqs,
                            context_emb,
                            context_img_len,
                            grid_sizes,
                            scail_pose_seq_len,
                            ref_t2,
                            (t_orig, h_orig, w_orig),
                            transformer_options,
                        )

                def _run_stage0_blocks_cuda0(state0):
                    x, e, e0, freqs, context_emb, context_img_len, grid_sizes, scail_pose_seq_len, ref_t2, orig_thw, transformer_options = state0
                    with torch.cuda.device(0):
                        for i in range(0, split_idx):
                            transformer_options["block_index"] = i
                            x = dm.blocks[i](
                                x,
                                e=e0,
                                freqs=freqs,
                                context=context_emb,
                                context_img_len=context_img_len,
                                transformer_options=transformer_options,
                            )
                    return (
                        x,
                        e,
                        e0,
                        freqs,
                        context_emb,
                        context_img_len,
                        grid_sizes,
                        scail_pose_seq_len,
                        ref_t2,
                        orig_thw,
                        transformer_options,
                    )

                def _stage0_cuda0(call_item):
                    return _run_stage0_blocks_cuda0(_prep_stage0_cuda0(call_item))

                def _to_cuda1(state0):
                    x, e, e0, freqs, context_emb, context_img_len, grid_sizes, scail_pose_seq_len, ref_t2, orig_thw, transformer_options = state0
                    x1 = x.to("cuda:1")
                    e0_1 = e0.to("cuda:1")
                    freqs1 = freqs.to("cuda:1")
                    ctx1 = context_emb.to("cuda:1")
                    del x, e0, freqs, context_emb
                    return (
                        x1,
                        e,
                        e0_1,
                        freqs1,
                        ctx1,
                        context_img_len,
                        grid_sizes,
                        scail_pose_seq_len,
                        ref_t2,
                        orig_thw,
                        transformer_options.copy(),
                    )

                def _enqueue_stage1_cuda1(state1):
                    x1, e, e0_1, freqs1, ctx1, context_img_len, grid_sizes, scail_pose_seq_len, ref_t2, orig_thw, transformer_options = state1
                    with torch.cuda.device(1):
                        for i in range(split_idx, len(dm.blocks)):
                            transformer_options["block_index"] = i
                            x1 = dm.blocks[i](
                                x1,
                                e=e0_1,
                                freqs=freqs1,
                                context=ctx1,
                                context_img_len=context_img_len,
                                transformer_options=transformer_options,
                            )
                    return x1, state1

                def _interleave_cuda1_and_cuda0(state1, call_item_curr):
                    """
                    Alternates 1 block on cuda:1 (Window w-1, blocks 18..39) and 1 block on cuda:0 (Window w, blocks 0..17)
                    in the single CPU thread so BOTH GPUs always execute in lockstep at 100% + 100% simultaneously,
                    even if CUDACachingAllocator ever synchronizes inside a block!
                    """
                    x1, e1, e0_1, freqs1, ctx1, cil1, gs1, sps1, rt1, othw1, topts1 = state1
                    with torch.cuda.device(1):
                        topts1["block_index"] = split_idx
                        x1 = dm.blocks[split_idx](
                            x1,
                            e=e0_1,
                            freqs=freqs1,
                            context=ctx1,
                            context_img_len=cil1,
                            transformer_options=topts1,
                        )
                    state0 = _prep_stage0_cuda0(call_item_curr)
                    x0, e0_vec, e0_0, freqs0, ctx0, cil0, gs0, sps0, rt0, othw0, topts0 = state0
                    rem1 = len(dm.blocks) - (split_idx + 1)
                    max_steps = max(rem1, split_idx)
                    for b_step in range(max_steps):
                        idx1 = split_idx + 1 + b_step
                        if idx1 < len(dm.blocks):
                            with torch.cuda.device(1):
                                topts1["block_index"] = idx1
                                x1 = dm.blocks[idx1](
                                    x1,
                                    e=e0_1,
                                    freqs=freqs1,
                                    context=ctx1,
                                    context_img_len=cil1,
                                    transformer_options=topts1,
                                )
                        if b_step < split_idx:
                            with torch.cuda.device(0):
                                topts0["block_index"] = b_step
                                x0 = dm.blocks[b_step](
                                    x0,
                                    e=e0_0,
                                    freqs=freqs0,
                                    context=ctx0,
                                    context_img_len=cil0,
                                    transformer_options=topts0,
                                )
                    out_state0 = (x0, e0_vec, e0_0, freqs0, ctx0, cil0, gs0, sps0, rt0, othw0, topts0)
                    return x1, state1, out_state0

                def _finish_stage2_cuda0(x1, state1):
                    _, e, e0_1, freqs1, ctx1, context_img_len, grid_sizes, scail_pose_seq_len, ref_t2, (t_orig, h_orig, w_orig), _ = state1
                    x = x1.to("cuda:0")
                    del x1, e0_1, freqs1, ctx1
                    with torch.cuda.device(0):
                        x = dm.head(x, e)
                        del e
                        if scail_pose_seq_len > 0:
                            x = x[:, :-scail_pose_seq_len]
                        x = dm.unpatchify(x, grid_sizes)
                        if ref_t2 > 0:
                            x = x[:, :, ref_t2:]
                        return x[:, :, :t_orig, :h_orig, :w_orig].detach().cpu()

                if not getattr(dm, "_async_overlap_hooked", False):
                    dm._pipe_mode = "direct"
                    dm._captured_calls = []
                    dm._replay_outputs = []

                    def _custom_dm_forward(*args, **kwargs):
                        mode = getattr(dm, "_pipe_mode", "direct")
                        if mode == "capture":
                            x_arg = args[0]
                            t_opts = kwargs.get("transformer_options", {}).copy()
                            kw_copy = {k: (_to_cpu_tree(v) if k != "transformer_options" else t_opts) for k, v in kwargs.items()}
                            dm._captured_calls.append((_to_cpu_tree(args), kw_copy))
                            return torch.zeros(
                                (x_arg.shape[0], dm.out_dim, x_arg.shape[2], x_arg.shape[3], x_arg.shape[4]),
                                device=x_arg.device,
                                dtype=x_arg.dtype,
                            )
                        elif mode == "replay":
                            out_cpu = dm._replay_outputs.pop(0)
                            return out_cpu.to(args[0].device, dtype=args[0].dtype)
                        else:
                            s0 = _stage0_cuda0((args, kwargs))
                            s1 = _to_cuda1(s0)
                            x1, s1 = _enqueue_stage1_cuda1(s1)
                            return _finish_stage2_cuda0(x1, s1).to(args[0].device, dtype=args[0].dtype)

                    dm._forward = _custom_dm_forward
                    dm._async_overlap_hooked = True

                ctx_handler = unet.model_options.get("context_handler")
                if ctx_handler is not None and not getattr(ctx_handler, "_async_overlap_exec", False):
                    orig_ctx_execute = ctx_handler.execute

                    def _async_overlap_execute(calc_cond_batch, model_arg, conds, x_in, timestep, model_options):
                        t_step0 = time.time()
                        dm._pipe_mode = "capture"
                        dm._captured_calls = []
                        orig_ctx_execute(calc_cond_batch, model_arg, conds, x_in, timestep, model_options)
                        calls = dm._captured_calls
                        dm._captured_calls = []
                        K = len(calls)

                        outputs = [None] * K
                        if K == 1:
                            s0 = _stage0_cuda0(calls[0])
                            s1 = _to_cuda1(s0)
                            x1, s1 = _enqueue_stage1_cuda1(s1)
                            outputs[0] = _finish_stage2_cuda0(x1, s1)
                        elif K > 1:
                            s0_curr = _stage0_cuda0(calls[0])
                            calls[0] = None
                            s1_prev = _to_cuda1(s0_curr)
                            del s0_curr
                            for w in range(1, K):
                                tw_p = time.time()
                                x1_prev, s1_prev, s0_curr = _interleave_cuda1_and_cuda0(s1_prev, calls[w])
                                calls[w] = None
                                outputs[w - 1] = _finish_stage2_cuda0(x1_prev, s1_prev)
                                del x1_prev, s1_prev
                                s1_prev = _to_cuda1(s0_curr)
                                del s0_curr
                                tot_s = max(1, len(model_options.get("transformer_options", {}).get("sample_sigmas", [0] * 9)) - 1)
                                print(
                                    f"   [DualGPU-Overlap] Step {ctx_handler._step + 1}/{tot_s} | Window {w}/{K} done ({time.time() - tw_p:.1f}s/win, cuda:0+cuda:1 100% lockstep)",
                                    flush=True,
                                )
                            x1_last, s1_prev = _enqueue_stage1_cuda1(s1_prev)
                            outputs[K - 1] = _finish_stage2_cuda0(x1_last, s1_prev)
                            del x1_last, s1_prev
                        tot_s = max(1, len(model_options.get("transformer_options", {}).get("sample_sigmas", [0] * 9)) - 1)
                        print(
                            f"✅ [DualGPU-Overlap] Step {ctx_handler._step + 1}/{tot_s} ({K} windows) COMPLETED in {time.time() - t_step0:.1f}s!",
                            flush=True,
                        )
                        dm._pipe_mode = "replay"
                        dm._replay_outputs = outputs
                        try:
                            return orig_ctx_execute(calc_cond_batch, model_arg, conds, x_in, timestep, model_options)
                        finally:
                            dm._pipe_mode = "direct"
                            dm._replay_outputs = []

                    ctx_handler.execute = _async_overlap_execute
                    ctx_handler._async_overlap_exec = True

                unet.model.to = lambda *a, **kw: unet.model
                unet.model.device = torch.device("cuda:0")
                unet.model.model_lowvram = False
                unet.model.lowvram_patch_counter = 0
                unet.model.model_loaded_weight_memory = int(5.6 * (1024 ** 3))
                unet.model.current_weight_patches_uuid = unet.patches_uuid

                def _lock_patcher(p):
                    p.partially_load = lambda *a, **kw: 0
                    p.partially_unload = lambda *a, **kw: 0
                    p.patch_model = lambda *a, **kw: p.model
                    p.unpatch_model = lambda *a, **kw: None
                    p.detach = lambda *a, **kw: p.model
                    p.model_patches_to = lambda *a, **kw: None
                    orig_c = p.clone

                    def _cloned(*a, **kw):
                        c = orig_c(*a, **kw)
                        return _lock_patcher(c)

                    p.clone = _cloned
                    return p

                _lock_patcher(unet)
                with torch.cuda.device(0):
                    torch.cuda.empty_cache()
                with torch.cuda.device(1):
                    torch.cuda.empty_cache()
                v0 = torch.cuda.memory_allocated(0) / (1024 ** 3)
                v1 = torch.cuda.memory_allocated(1) / (1024 ** 3)
                print(f"[SCAIL2-DualGPU] Sharding locked! VRAM allocated: cuda:0={v0:.2f} GiB, cuda:1={v1:.2f} GiB", flush=True)

            _WORKER_CACHE["unet"] = unet
            _WORKER_CACHE["unet_key"] = cache_key
            _WORKER_CACHE["ctx_info"] = f"{ctx_len}/{ctx_ovl}"
        else:
            unet = _WORKER_CACHE["unet"]

        actual_steps = int(steps)
        actual_cfg = 1.0 if turbo_mode else float(cfg)
        ctx_info_str = _WORKER_CACHE.get("ctx_info", "81/29")

        print(
            f"[SCAIL2-GPU-Stage2] Running KSampler (frames={total_frames}, steps={actual_steps}, "
            f"cfg={actual_cfg}, pose_strength={pose_strength}, context_window={ctx_info_str})...",
            flush=True,
        )
        sampler_model = unet
        lc_thresh = max(0.0, float(lazycache_threshold))
        if lc_thresh > 0.0 and actual_steps >= 15:
            try:
                from comfy_extras.nodes_easycache import LazyCacheNode

                sampler_model = LazyCacheNode.execute(
                    model=unet,
                    reuse_threshold=lc_thresh,
                    start_percent=0.25,
                    end_percent=0.90,
                    verbose=False,
                )[0]
                print(
                    f"[Node 355] LazyCache ENABLED (threshold={lc_thresh:.2f}, start=0.25, end=0.90).",
                    flush=True,
                )
            except Exception as lc_exc:
                print(f"[Node 355] LazyCache skipped ({lc_exc}); using standard KSampler.", flush=True)
        elif lc_thresh > 0.0:
            print(
                f"[Node 355] LazyCache bypassed for low-step distilled run (steps={actual_steps} < 15) to prevent color/latent corruption.",
                flush=True,
            )

        # Node 331: KSampler [seed, 'randomize', 6, 1, 'euler', 'simple', 1]
        sampled_latent = nodes.KSampler().sample(
            model=sampler_model,
            seed=int(seed),
            steps=actual_steps,
            cfg=actual_cfg,
            sampler_name="euler",
            scheduler="simple",
            positive=pos_c,
            negative=neg_c,
            latent_image=lat_c,
            denoise=1.0,
        )[0]
        if is_low_vram_gpu:
            _WORKER_CACHE.pop("unet", None)
            _WORKER_CACHE.pop("unet_key", None)
            del unet
        mm.unload_all_models()
        mm.cleanup_models()
        mm.soft_empty_cache()

        if "vae" not in _WORKER_CACHE:
            _WORKER_CACHE["vae"] = nodes.VAELoader().load_vae("wan_2.1_vae.safetensors")[0]
        vae = _WORKER_CACHE["vae"]

        decode_tile = 512 if ((is_low_vram_gpu or is_medium_vram_gpu) and max(int(width), int(height)) >= 1024) else 768
        print(
            f"[SCAIL2-GPU-Stage2] Running VAEDecodeTiled [{decode_tile}, 64, 4096, 4] on {total_frames} frames...",
            flush=True,
        )
        # Node 351: VAEDecodeTiled [768, 64, 4096, 4] (512 tile on 24GB/32GB HD to avoid OOM)
        decoded_images = nodes.VAEDecodeTiled().decode(
            vae=vae,
            samples=sampled_latent,
            tile_size=decode_tile,
            overlap=64,
            temporal_size=4096,
            temporal_overlap=4,
        )[0]
        output_frames_uint8 = (
            torch.clamp(decoded_images.detach().cpu(), 0.0, 1.0).numpy() * 255.0
        ).astype(np.uint8)
        if is_low_vram_gpu or is_medium_vram_gpu:
            _WORKER_CACHE.pop("vae", None)
            del vae
            mm.unload_all_models()
            mm.cleanup_models()
            mm.soft_empty_cache()

    return output_frames_uint8


def run_scail2_comfy_pipeline_on_gpu(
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
    stage1 = run_stage1_sam3_and_text_on_gpu(
        ref_image_np=ref_image_np,
        pose_video_np=pose_video_np,
        prompt=prompt,
        negative_prompt=negative_prompt,
        replace_mode=replace_mode,
        sam3_video_prompt=sam3_video_prompt,
        sam3_image_prompt=sam3_image_prompt,
        sam3_max_objects=sam3_max_objects,
    )
    out_uint8 = run_stage2_context_window_scail2_on_gpu(
        ref_image_np=ref_image_np,
        pose_video_np=pose_video_np,
        stage1_data=stage1,
        width=width,
        height=height,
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
    return out_uint8, stage1["sam3_mask_uint8"]


def encode_scail2_video_on_cpu(
    frames_uint8: np.ndarray,
    fps: int = 24,
    driving_video_path: Optional[str] = None,
    start_sec: float = 0.0,
    duration_sec: float = 3.0,
    keep_audio: bool = True,
    hd_upscale_sharpen: bool = True,
    prefix: str = "Wan21_SCAIL2",
    save_to_workspace: bool = False,
) -> str:
    out_dir = Path(tempfile.gettempdir()) / "scail2_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    uid = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
    raw_mp4 = str(out_dir / f"{prefix}_raw_{uid}.mp4")
    final_mp4 = str(out_dir / f"{prefix}_{uid}.mp4")

    def _maybe_persist_to_workspace(src_path: str) -> str:
        if save_to_workspace:
            ws_root = Path("/workspace")
            if ws_root.exists() and os.access(str(ws_root), os.W_OK):
                try:
                    ws_out = ws_root / "outputs"
                    ws_out.mkdir(parents=True, exist_ok=True)
                    dst = ws_out / Path(src_path).name
                    shutil.copy2(src_path, str(dst))
                    print(f"[Node 358] Saved persistent copy -> {dst}", flush=True)
                except Exception as exc:
                    print(f"[Node 358] Failed to copy to /workspace/outputs: {exc}", flush=True)
        return src_path

    h, w = frames_uint8.shape[1:3]
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        import imageio
        writer = imageio.get_writer(final_mp4, fps=fps, codec="libx264", quality=9)
        for f in frames_uint8:
            writer.append_data(f)
        writer.close()
        return _maybe_persist_to_workspace(final_mp4)

    vf_filters = []
    if hd_upscale_sharpen:
        if h > w and h < 1280:
            vf_filters.append("scale=720:1280:flags=lanczos:out_color_matrix=bt709")
        elif w > h and w < 1280:
            vf_filters.append("scale=1280:720:flags=lanczos:out_color_matrix=bt709")
        elif w == h and w < 1024:
            vf_filters.append("scale=1024:1024:flags=lanczos:out_color_matrix=bt709")
        else:
            vf_filters.append("scale=out_color_matrix=bt709")
        vf_filters.append("unsharp=3:3:0.35:3:3:0.0")
    else:
        vf_filters.append("scale=out_color_matrix=bt709")

    enc_cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
    ]
    if vf_filters:
        enc_cmd.extend(["-vf", ",".join(vf_filters)])
    enc_cmd.extend(
        [
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
            raw_mp4,
        ]
    )

    proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc.communicate(input=frames_uint8.tobytes())

    if not keep_audio or not driving_video_path:
        return _maybe_persist_to_workspace(raw_mp4)

    mux_cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        raw_mp4,
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-t",
        f"{max(0.5, duration_sec):.3f}",
        "-i",
        driving_video_path,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-shortest",
        "-movflags",
        "+faststart",
        final_mp4,
    ]
    res = subprocess.run(mux_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode == 0 and os.path.exists(final_mp4) and os.path.getsize(final_mp4) > 1024:
        return _maybe_persist_to_workspace(final_mp4)
    return _maybe_persist_to_workspace(raw_mp4)


def match_video_color_to_reference(
    frames_uint8: np.ndarray,
    ref_rgb_uint8: np.ndarray,
    strength: float = 0.35,
) -> np.ndarray:
    """
    Node 357: Global CIE-LAB Reference Color & Tone Match (zero temporal flicker).
    Computes global mean/std across uniformly sampled video frames and gently shifts
    brightness/contrast/white-balance toward the reference image while keeping natural color fidelity.
    """
    s = max(0.0, min(1.0, float(strength)))
    if s <= 0.0 or frames_uint8.ndim != 4 or frames_uint8.shape[0] == 0 or ref_rgb_uint8.ndim != 3:
        return frames_uint8

    t0 = time.time()
    n = frames_uint8.shape[0]
    ref_lab = cv2.cvtColor(np.ascontiguousarray(ref_rgb_uint8, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_mean = ref_lab.mean(axis=(0, 1), keepdims=True)
    ref_std = ref_lab.std(axis=(0, 1), keepdims=True)

    stride = max(1, n // 16)
    sample_labs = [
        cv2.cvtColor(np.ascontiguousarray(frames_uint8[i], dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        for i in range(0, n, stride)
    ]
    sample_stack = np.stack(sample_labs, axis=0)
    vid_mean = sample_stack.mean(axis=(0, 1, 2), keepdims=False).reshape(1, 1, 3)
    vid_std = sample_stack.std(axis=(0, 1, 2), keepdims=False).reshape(1, 1, 3)
    ratio = np.clip(ref_std / np.maximum(vid_std, 1.0), 0.78, 1.30)

    out = np.empty_like(frames_uint8, dtype=np.uint8)
    for i in range(n):
        lab = cv2.cvtColor(np.ascontiguousarray(frames_uint8[i], dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        matched = (lab - vid_mean) * ratio + ref_mean
        out_lab = np.clip((1.0 - s) * lab + s * matched, 0.0, 255.0).astype(np.uint8)
        out[i] = cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)

    print(f"[Node 357] Global LAB reference color match (strength={s:.2f}) done in {time.time() - t0:.2f}s", flush=True)
    return out


def interpolate_frames_2x(frames_uint8: np.ndarray) -> np.ndarray:
    """
    Node 356: Occlusion-Aware 2x Frame Interpolation (e.g., 16 FPS 81 frames -> 32 FPS 161 frames),
    preserving exact video duration (2*N - 1 frames).
    Uses GPU RAFT-Large (768px) bidirectional warping with forward-backward cycle-consistency
    occlusion masks when CUDA is available, falling back to RAFT-Small or CPU OpenCV DIS.
    """
    if frames_uint8.ndim != 4 or frames_uint8.shape[0] < 2:
        return frames_uint8

    t0 = time.time()
    n, h, w, _ = frames_uint8.shape
    mid_frames: Optional[np.ndarray] = None

    if torch.cuda.is_available():
        model = None
        try:
            import torch.nn.functional as F
            from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

            device = torch.device("cuda:0")
            model_name = "RAFT-Small"
            try:
                from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

                model = raft_large(weights=Raft_Large_Weights.DEFAULT, progress=False).to(device).eval()
                model_name = "RAFT-Large"
            except Exception:
                model = raft_small(weights=Raft_Small_Weights.DEFAULT, progress=False).to(device).eval()

            scale = min(1.0, 768.0 / float(max(h, w)))
            flow_h = max(16, (int(round(h * scale)) // 8) * 8)
            flow_w = max(16, (int(round(w * scale)) // 8) * 8)

            gy, gx = torch.meshgrid(
                torch.linspace(-1.0, 1.0, h, device=device),
                torch.linspace(-1.0, 1.0, w, device=device),
                indexing="ij",
            )
            base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # (1, H, W, 2)

            norm_x = 2.0 / max(1.0, float(w - 1))
            norm_y = 2.0 / max(1.0, float(h - 1))
            scale_x = float(w) / float(flow_w)
            scale_y = float(h) / float(flow_h)

            mids_list: List[np.ndarray] = []
            batch_size = 4
            with torch.inference_mode():
                for start in range(0, n - 1, batch_size):
                    end = min(n - 1, start + batch_size)
                    f0 = torch.from_numpy(frames_uint8[start:end]).to(device).permute(0, 3, 1, 2).float() / 255.0
                    f1 = torch.from_numpy(frames_uint8[start + 1 : end + 1]).to(device).permute(0, 3, 1, 2).float() / 255.0

                    s0 = F.interpolate(f0, size=(flow_h, flow_w), mode="bilinear", align_corners=False) * 2.0 - 1.0
                    s1 = F.interpolate(f1, size=(flow_h, flow_w), mode="bilinear", align_corners=False) * 2.0 - 1.0

                    flow_01 = model(s0, s1)[-1]
                    flow_10 = model(s1, s0)[-1]

                    flow_01_up = F.interpolate(flow_01, size=(h, w), mode="bilinear", align_corners=False)
                    flow_10_up = F.interpolate(flow_10, size=(h, w), mode="bilinear", align_corners=False)

                    f01_px = torch.stack([flow_01_up[:, 0] * scale_x, flow_01_up[:, 1] * scale_y], dim=1)
                    f10_px = torch.stack([flow_10_up[:, 0] * scale_x, flow_10_up[:, 1] * scale_y], dim=1)

                    disp_01 = torch.stack([f01_px[:, 0] * norm_x, f01_px[:, 1] * norm_y], dim=-1)
                    disp_10 = torch.stack([f10_px[:, 0] * norm_x, f10_px[:, 1] * norm_y], dim=-1)

                    f10_at_f0 = F.grid_sample(
                        f10_px, base_grid + disp_01, mode="bilinear", padding_mode="border", align_corners=True
                    )
                    err_0 = torch.linalg.vector_norm(f01_px + f10_at_f0, dim=1, keepdim=True)
                    f01_at_f1 = F.grid_sample(
                        f01_px, base_grid + disp_10, mode="bilinear", padding_mode="border", align_corners=True
                    )
                    err_1 = torch.linalg.vector_norm(f10_px + f01_at_f1, dim=1, keepdim=True)

                    grid_0 = base_grid + 0.5 * disp_10
                    grid_1 = base_grid + 0.5 * disp_01

                    w0 = F.grid_sample(f0, grid_0, mode="bilinear", padding_mode="border", align_corners=True)
                    w1 = F.grid_sample(f1, grid_1, mode="bilinear", padding_mode="border", align_corners=True)
                    occ_0 = F.grid_sample(err_0, grid_0, mode="bilinear", padding_mode="border", align_corners=True)
                    occ_1 = F.grid_sample(err_1, grid_1, mode="bilinear", padding_mode="border", align_corners=True)

                    conf_0 = torch.exp(-torch.clamp(occ_0, 0.0, 30.0) / 3.0)
                    conf_1 = torch.exp(-torch.clamp(occ_1, 0.0, 30.0) / 3.0)
                    w_alpha = conf_0 / (conf_0 + conf_1 + 1e-6)

                    mid = torch.clamp(w_alpha * w0 + (1.0 - w_alpha) * w1, 0.0, 1.0)
                    mid_u8 = (mid.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
                    mids_list.append(mid_u8)

            mid_frames = np.concatenate(mids_list, axis=0)
            print(
                f"[Node 356] GPU {model_name} occlusion-aware 2x interpolation ({n} -> {2 * n - 1} frames) done in {time.time() - t0:.2f}s",
                flush=True,
            )
        except Exception as exc:
            print(f"[Node 356] GPU RAFT fallback to CPU DIS Optical Flow: {exc}", flush=True)
            mid_frames = None
        finally:
            if model is not None:
                del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if mid_frames is None:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mids_cpu: List[np.ndarray] = []
        prev_gray = cv2.cvtColor(frames_uint8[0], cv2.COLOR_RGB2GRAY)
        for i in range(n - 1):
            next_gray = cv2.cvtColor(frames_uint8[i + 1], cv2.COLOR_RGB2GRAY)
            flow_01 = dis.calc(prev_gray, next_gray, None)
            flow_10 = dis.calc(next_gray, prev_gray, None)
            map0_x = grid_x + 0.5 * flow_10[..., 0]
            map0_y = grid_y + 0.5 * flow_10[..., 1]
            map1_x = grid_x + 0.5 * flow_01[..., 0]
            map1_y = grid_y + 0.5 * flow_01[..., 1]
            w0 = cv2.remap(frames_uint8[i], map0_x, map0_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w1 = cv2.remap(frames_uint8[i + 1], map1_x, map1_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mid = ((w0.astype(np.float32) + w1.astype(np.float32)) * 0.5).clip(0, 255).astype(np.uint8)
            mids_cpu.append(mid)
            prev_gray = next_gray
        mid_frames = np.stack(mids_cpu, axis=0)
        print(f"[Node 356] CPU DIS 2x interpolation ({n} -> {2 * n - 1} frames) done in {time.time() - t0:.2f}s", flush=True)

    out = np.empty((2 * n - 1, h, w, 3), dtype=np.uint8)
    out[0::2] = frames_uint8
    out[1::2] = mid_frames
    return out


def encode_frames_uint8_to_mp4_bytes(
    frames_uint8: np.ndarray,
    fps: int = 24,
    crf: int = 17,
) -> bytes:
    """
    Compresses an (N, H, W, 3) uint8 RGB array into H.264 MP4 bytes so
    RunPod Serverless payloads stay well under the 10MB/20MB JSON limit.
    """
    if frames_uint8.ndim != 4 or frames_uint8.shape[0] == 0:
        raise ValueError("frames_uint8 must have shape (N, H, W, 3) with N > 0")
    frames_uint8 = np.ascontiguousarray(frames_uint8, dtype=np.uint8)
    _, h, w, _ = frames_uint8.shape

    fd, tmp_mp4 = tempfile.mkstemp(suffix=".mp4", prefix="scail2_tx_")
    os.close(fd)
    try:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-s",
                f"{w}x{h}",
                "-pix_fmt",
                "rgb24",
                "-r",
                str(int(fps)),
                "-i",
                "-",
                "-vf",
                "scale=out_color_matrix=bt709",
                "-c:v",
                "libx264",
                "-crf",
                str(int(crf)),
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_range",
                "tv",
                "-movflags",
                "+faststart",
                tmp_mp4,
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            _, stderr_bytes = proc.communicate(input=frames_uint8.tobytes())
            if proc.returncode != 0 or not os.path.exists(tmp_mp4) or os.path.getsize(tmp_mp4) == 0:
                raise RuntimeError(f"ffmpeg encode failed: {stderr_bytes.decode('utf-8', errors='ignore')}")
        else:
            import imageio

            writer = imageio.get_writer(tmp_mp4, fps=int(fps), codec="libx264", quality=9)
            for f in frames_uint8:
                writer.append_data(f)
            writer.close()

        return Path(tmp_mp4).read_bytes()
    finally:
        try:
            os.remove(tmp_mp4)
        except OSError:
            pass


def decode_mp4_bytes_to_frames_uint8(mp4_bytes: bytes) -> np.ndarray:
    """
    Decodes H.264 MP4 bytes back into an (N, H, W, 3) uint8 RGB numpy array.
    """
    if not mp4_bytes:
        raise ValueError("Empty MP4 bytes")
    fd, tmp_mp4 = tempfile.mkstemp(suffix=".mp4", prefix="scail2_rx_")
    os.close(fd)
    try:
        Path(tmp_mp4).write_bytes(mp4_bytes)
        cap = cv2.VideoCapture(tmp_mp4)
        frames: List[np.ndarray] = []
        if cap.isOpened():
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            cap.release()
        if frames:
            return np.stack(frames, axis=0).astype(np.uint8)

        import imageio.v3 as iio

        arr = iio.imread(tmp_mp4, plugin="pyav")
        return np.asarray(arr, dtype=np.uint8)
    finally:
        try:
            os.remove(tmp_mp4)
        except OSError:
            pass
