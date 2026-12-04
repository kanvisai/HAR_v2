#!/usr/bin/env bash
# Clone HOI-DETR + download Hands23-trained weights. Does NOT install PyTorch/mmcv.
# Isolated env for RTX 5090: see comments at the bottom (do not mix with har/.venv).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${HOI_DETR_ROOT:-$ROOT/third_party/HOI-DETR}"
CKPT_DIR="$REPO/checkpoints"
CKPT="$CKPT_DIR/epoch_5.pth"
CKPT_URL="https://huggingface.co/ahmaddarkhalil/hoi-detr/resolve/main/epoch_5.pth"

mkdir -p "$(dirname "$REPO")"
if [[ ! -d "$REPO/.git" ]]; then
  echo "[setup] cloning HOI-DETR → $REPO"
  git clone --depth 1 https://github.com/AhmadDarKhalil/HOI-DETR.git "$REPO"
else
  echo "[setup] repo already present: $REPO"
fi

mkdir -p "$CKPT_DIR"
# Incomplete wget leaves a short file; only skip if it looks complete (~5.5 GiB).
if [[ -f "$CKPT" ]] && [[ "$(stat -c%s "$CKPT" 2>/dev/null || echo 0)" -gt 5000000000 ]]; then
  echo "[setup] checkpoint already present: $CKPT"
else
  echo "[setup] downloading epoch_5.pth (~5.5 GB) from Hugging Face Xet CDN…"
  echo "[setup] wget de 1 conexión suele ir lento (CDN US). Preferimos aria2 / hf."
  if command -v aria2c >/dev/null; then
    aria2c -c -x 16 -s 16 -k 1M --file-allocation=none \
      -d "$CKPT_DIR" -o epoch_5.pth "$CKPT_URL"
  elif command -v hf >/dev/null; then
    HF_XET_HIGH_PERFORMANCE=1 hf download ahmaddarkhalil/hoi-detr epoch_5.pth \
      --local-dir "$CKPT_DIR"
  elif command -v wget >/dev/null; then
    wget -c -O "$CKPT" "$CKPT_URL"
  else
    curl -L -C - -o "$CKPT" "$CKPT_URL"
  fi
fi

echo
echo "Next: isolated Python 3.10 env (NOT har/.venv), then:"
echo "  export HOI_DETR_ROOT=$REPO"
echo "  export HOI_DETR_CHECKPOINT=$CKPT"
echo "  export HOI_DETR_PYTHON=/path/to/codetr/bin/python"
echo
echo "RTX 5090 (sm_120) — PyTorch 1.11 / mmcv wheels will NOT work."
echo "Use recent PyTorch + CUDA 12.8, build mmcv v1.7.2 from source:"
echo "  conda create -n codetr python=3.10 -y && conda activate codetr"
echo "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
echo "  pip install 'numpy<2' 'scipy<1.13' opencv-python-headless timm fairscale==0.4.13 yapf==0.40.1 pycocotools"
echo "  git clone --branch v1.7.2 https://github.com/open-mmlab/mmcv.git && cd mmcv"
echo "  export TORCH_CUDA_ARCH_LIST=12.0 MMCV_WITH_OPS=1 FORCE_CUDA=1"
echo "  python setup.py develop"
echo "  cd $REPO && pip install -e .   # or mim install mmdet==2.25.3 and relax mmcv version assert"
echo "If the mmcv/Detectron-style build fails, stop and keep the exact error; do not mix this into har/.venv."
echo
echo "Free GPU memory before the visor (Qwen + HOI together will OOM):"
echo "  nvidia-smi"
echo "  ../har/.venv/bin/python3 hand_object_viewer_tk.py"
