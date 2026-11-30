#!/usr/bin/env bash
set -e

mkdir -p /workspace/hf_cache /workspace/hf_cache/torch_hub /workspace/.cache/pip /workspace/pydeps /workspace/outputs
exec >> /workspace/pod_boot.log 2>&1
echo "=== [POD-INIT] Boot started at $(date -u) ==="

export DEBIAN_FRONTEND=noninteractive
export HF_HOME="/workspace/hf_cache"
export TORCH_HOME="/workspace/hf_cache/torch_hub"
export COMFY_ROOT="/workspace/ComfyUI"
export PIP_CACHE_DIR="/workspace/.cache/pip"
export PIP_BREAK_SYSTEM_PACKAGES=1
export PIP_ROOT_USER_ACTION=ignore
export HF_HUB_ENABLE_HF_TRANSFER=1
export SCAIL2_PREFETCH_ON_STARTUP=1
export PYTHONUNBUFFERED=1
export PYTHONUSERBASE="/workspace/pydeps"
export PATH="/workspace/pydeps/bin:${PATH}"

USE_USER_SITE="$(python3 -c 'import site; print(1 if site.ENABLE_USER_SITE else 0)')"
USER_SITE=""
if [ "$USE_USER_SITE" = "1" ]; then
    USER_SITE="$(python3 -c 'import site; print(site.getusersitepackages())')"
    mkdir -p "$USER_SITE"
    export PYTHONPATH="${USER_SITE}:${PYTHONPATH:-}"
fi

# 1. Ensure system dependencies (ffmpeg, git, OpenCV runtime libs)
NEED_APT=0
command -v ffmpeg >/dev/null 2>&1 || NEED_APT=1
command -v git >/dev/null 2>&1 || NEED_APT=1
command -v curl >/dev/null 2>&1 || NEED_APT=1
if [ "$NEED_APT" -eq 1 ]; then
    echo "[POD-INIT] Installing ffmpeg, git, curl, and OpenCV libs..."
    apt-get update && apt-get install -y --no-install-recommends ffmpeg git libgl1 libglib2.0-0 ca-certificates curl
    rm -rf /var/lib/apt/lists/*
fi

cd /workspace/wan-motion-studio

# 2. Persistent /workspace/pydeps fast-boot cache (keeps container's torch + CUDA 13.0 untouched)
grep -vE '^(runpod|#|[[:space:]]*$)' /workspace/wan-motion-studio/requirements.txt > /tmp/pod_requirements.txt
REQ_HASH="$(sha256sum /tmp/pod_requirements.txt | awk '{print $1}')"
PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}{sys.version_info.minor}")')"
HASH_FILE="/workspace/pydeps/.req_hash_py${PY_VER}"

if [ -f "$HASH_FILE" ] && [ "$(cat "$HASH_FILE" 2>/dev/null || true)" = "$REQ_HASH" ] && python3 -c "import torch, torchvision, diffusers, transformers, gradio, comfy_kitchen, sageattention" >/dev/null 2>&1; then
    echo "[POD-INIT] Persistent /workspace/pydeps cache HIT ($USER_SITE). Skipping pip install (0s)!"
elif python3 -c "import torch, torchvision, diffusers, transformers, gradio, comfy_kitchen, sageattention" >/dev/null 2>&1 && { [ -z "$USER_SITE" ] || [ ! -d "$USER_SITE/gradio" ]; }; then
    echo "[POD-INIT] Pre-baked container dependencies + SageAttention detected. Skipping pip install (0s)!"
else
    PYTHONPATH="" PYTHONNOUSERSITE=1 python3 - <<'PYEOF' > /tmp/sys_constraints.txt
import importlib.metadata as m
for pkg in ("torch", "torchvision", "torchaudio", "triton", "cryptography"):
    try:
        print(f"{pkg}=={m.version(pkg)}")
    except m.PackageNotFoundError:
        pass
PYEOF
    echo "[POD-INIT] Installing Python dependencies + SageAttention into /workspace/pydeps (pinning container torch/CUDA)..."
    if [ "$USE_USER_SITE" = "1" ]; then
        pip install --user --no-warn-script-location --prefer-binary --upgrade-strategy only-if-needed -c /tmp/sys_constraints.txt -r /tmp/pod_requirements.txt "gradio>=5.29.0,<6.0.0" "sageattention>=1.0.6"
        for core_pkg in torch torchvision torchaudio triton; do
            if PYTHONPATH="" PYTHONNOUSERSITE=1 python3 -c "import ${core_pkg}" >/dev/null 2>&1; then
                rm -rf "$USER_SITE/${core_pkg}" "$USER_SITE/${core_pkg}-"*.dist-info
            fi
        done
        if PYTHONPATH="" PYTHONNOUSERSITE=1 python3 -c "import torch" >/dev/null 2>&1; then
            rm -rf "$USER_SITE/nvidia" "$USER_SITE"/nvidia_*.dist-info
        fi
    else
        pip install --prefer-binary --upgrade-strategy only-if-needed -c /tmp/sys_constraints.txt -r /tmp/pod_requirements.txt "gradio>=5.29.0,<6.0.0" "sageattention>=1.0.6"
    fi
    if ! python3 -c "import torchvision" >/dev/null 2>&1; then
        echo "[POD-INIT] Installing torchvision matching container torch/CUDA..."
        if [ "$USE_USER_SITE" = "1" ]; then
            pip install --user --no-deps --no-warn-script-location --prefer-binary --index-url https://download.pytorch.org/whl/cu130 torchvision==0.24.1+cu130 || \
            pip install --user --no-deps --no-warn-script-location --prefer-binary torchvision==0.24.1
        else
            pip install --no-deps --prefer-binary --index-url https://download.pytorch.org/whl/cu130 torchvision==0.24.1+cu130 || \
            pip install --no-deps --prefer-binary torchvision==0.24.1
        fi
    fi
    python3 -c "import torch, torchvision, diffusers, transformers, gradio, comfy_kitchen, sageattention; print('[POD-INIT] Verified pydeps | torch:', torch.__version__, '| torchvision:', torchvision.__version__, '| CUDA:', torch.version.cuda)"
    echo "$REQ_HASH" > "$HASH_FILE"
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
