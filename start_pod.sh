#!/usr/bin/env bash
set -e

mkdir -p /workspace/hf_cache /workspace/.cache/pip
exec >> /workspace/pod_boot.log 2>&1
echo "=== [POD-INIT] Boot started at $(date -u) ==="

export DEBIAN_FRONTEND=noninteractive
export HF_HOME="/workspace/hf_cache"
export COMFY_ROOT="/workspace/ComfyUI"
export PIP_CACHE_DIR="/workspace/.cache/pip"
export PIP_BREAK_SYSTEM_PACKAGES=1
export PIP_ROOT_USER_ACTION=ignore
export HF_HUB_ENABLE_HF_TRANSFER=1
export SCAIL2_PREFETCH_ON_STARTUP=1
export PYTHONUNBUFFERED=1

# 1. Ensure system dependencies (ffmpeg, git, OpenCV runtime libs)
NEED_APT=0
command -v ffmpeg >/dev/null 2>&1 || NEED_APT=1
command -v git >/dev/null 2>&1 || NEED_APT=1
if [ "$NEED_APT" -eq 1 ]; then
    echo "[POD-INIT] Installing ffmpeg, git, and OpenCV libs..."
    apt-get update && apt-get install -y --no-install-recommends ffmpeg git libgl1 libglib2.0-0 ca-certificates curl
    rm -rf /var/lib/apt/lists/*
fi

cd /workspace/wan-motion-studio

# 2. Skip pip install when running inside pre-baked :pod-cu130 Docker image
if python3 -c "import diffusers, transformers, gradio, comfy_kitchen, sageattention" >/dev/null 2>&1; then
    echo "[POD-INIT] Pre-baked dependencies + SageAttention detected. Skipping pip install (0s)!"
else
    grep -vE '^runpod' /workspace/wan-motion-studio/requirements.txt > /tmp/pod_requirements.txt
    echo "[POD-INIT] Installing Python dependencies + SageAttention (--prefer-binary)..."
    pip install --prefer-binary -r /tmp/pod_requirements.txt "gradio>=5.29.0,<6.0.0" "sageattention>=1.0.6"
fi

# 3. Start Cloudflare Quick Tunnel in background for fast direct upload (*.trycloudflare.com)
CF_BIN=""
if [ -x /usr/local/bin/cloudflared ]; then
    CF_BIN="/usr/local/bin/cloudflared"
elif [ -x /workspace/cloudflared ]; then
    CF_BIN="/workspace/cloudflared"
else
    echo "[POD-INIT] Downloading cloudflared binary to /workspace/cloudflared..."
    curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /workspace/cloudflared || true
    chmod +x /workspace/cloudflared 2>/dev/null || true
    [ -x /workspace/cloudflared ] && CF_BIN="/workspace/cloudflared"
fi

if [ -n "$CF_BIN" ]; then
    pkill -f "cloudflared tunnel" 2>/dev/null || true
    nohup "$CF_BIN" tunnel --no-autoupdate --url http://127.0.0.1:7860 > /workspace/cloudflared.log 2>&1 &
    echo "[POD-INIT] Cloudflare Quick Tunnel started via $CF_BIN (check /workspace/cloudflared.log for URL)."
fi

echo "[POD-INIT] Launching Wan Motion Studio (SCAIL-2 14B + SAM 3.1) on http://0.0.0.0:7860 ..."
exec python3 -u /workspace/wan-motion-studio/app.py
