#!/usr/bin/env bash
set -e

mkdir -p /workspace/hf_cache
exec > >(tee -a /workspace/pod_boot.log) 2>&1
echo "=== [POD-INIT] Boot started at $(date -u) ==="

export DEBIAN_FRONTEND=noninteractive
export HF_HOME="/workspace/hf_cache"
export COMFY_ROOT="/workspace/ComfyUI"
export HF_HUB_ENABLE_HF_TRANSFER=1
export SCAIL2_PREFETCH_ON_STARTUP=1
export PYTHONUNBUFFERED=1

# 1. Ensure system dependencies (ffmpeg, git, python3-venv, OpenCV runtime libs)
NEED_APT=0
command -v ffmpeg >/dev/null 2>&1 || NEED_APT=1
command -v git >/dev/null 2>&1 || NEED_APT=1
python3 -c "import venv, ensurepip" >/dev/null 2>&1 || NEED_APT=1
if [ "$NEED_APT" -eq 1 ]; then
    echo "[POD-INIT] Installing ffmpeg, git, python3-venv, and OpenCV libs..."
    apt-get update && apt-get install -y --no-install-recommends ffmpeg git python3-venv libgl1 libglib2.0-0 ca-certificates
    rm -rf /var/lib/apt/lists/*
fi

# 2. Clone or update repository inside /workspace/wan-motion-studio
if [ ! -d "/workspace/wan-motion-studio/.git" ]; then
    echo "[POD-INIT] Cloning wan-motion-studio into /workspace/wan-motion-studio..."
    git clone https://github.com/tungpcco/wan-motion-studio.git /workspace/wan-motion-studio
else
    cd /workspace/wan-motion-studio
    git pull --ff-only || true
fi

cd /workspace/wan-motion-studio

# 3. Persistent virtualenv on Network Volume inheriting base PyTorch + CUDA
if [ ! -f "/workspace/venv/.deps_installed_v2" ]; then
    rm -rf /workspace/venv
    echo "[POD-INIT] Creating persistent venv at /workspace/venv (--system-site-packages)..."
    python3 -m venv --system-site-packages /workspace/venv
    source /workspace/venv/bin/activate
    echo "[POD-INIT] Installing Python dependencies into /workspace/venv (one-time setup)..."
    pip install --upgrade pip
    pip install -r /workspace/wan-motion-studio/requirements.txt "gradio>=5.29.0"
    touch /workspace/venv/.deps_installed_v2
else
    source /workspace/venv/bin/activate
fi

echo "[POD-INIT] Launching Wan Motion Studio (SCAIL-2 14B + SAM 3.1) on http://0.0.0.0:7860 ..."
exec python -u /workspace/wan-motion-studio/app.py
