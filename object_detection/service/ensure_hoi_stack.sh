#!/usr/bin/env bash
# Idempotent HOI-DETR + Miniforge codetr inside the GPU container (RTX 5090 / sm_120).
set -euo pipefail

PERSIST="${KANVIS_HARHOI_PERSIST:-/opt/kanvis-harhoi-persist}"
HOI_ROOT="${HOI_DETR_ROOT:-$PERSIST/HOI-DETR}"
MINIFORGE="${MINIFORGE_ROOT:-$PERSIST/miniforge3}"
ENV_NAME="${HOI_CONDA_ENV:-codetr}"
PYTHON="$MINIFORGE/envs/$ENV_NAME/bin/python"
STAMP="$MINIFORGE/envs/$ENV_NAME/.kanvis_hoi_stack_ready"
CKPT="${HOI_DETR_CHECKPOINT:-$HOI_ROOT/checkpoints/epoch_5.pth}"
CKPT_URL="${HOI_DETR_CHECKPOINT_URL:-https://huggingface.co/ahmaddarkhalil/hoi-detr/resolve/main/epoch_5.pth}"
HOI_REPO="${HOI_DETR_GIT_URL:-https://github.com/AhmadDarKhalil/HOI-DETR.git}"
MINIFORGE_INSTALLER="${MINIFORGE_INSTALLER_URL:-https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh}"

log() { echo "[bootstrap] $*" >&2; }

if [[ -f "$STAMP" ]] && [[ -x "$PYTHON" ]] && [[ -f "$CKPT" ]]; then
  log "listo ($STAMP)"
  exit 0
fi

mkdir -p "$PERSIST" "$(dirname "$HOI_ROOT")"

ensure_hoi_repo() {
  if [[ -d "$HOI_ROOT/.git" ]]; then
    log "repo HOI-DETR ya presente: $HOI_ROOT"
    return 0
  fi
  if [[ -d "$HOI_ROOT/mmdet" ]] || [[ -d "$HOI_ROOT/projects" ]]; then
    log "código HOI-DETR en $HOI_ROOT (sin .git); se reutiliza"
    return 0
  fi
  if [[ -e "$HOI_ROOT" ]]; then
    if [[ -z "$(ls -A "$HOI_ROOT" 2>/dev/null || true)" ]]; then
      rmdir "$HOI_ROOT" 2>/dev/null || rm -rf "$HOI_ROOT"
    else
      log "AVISO: $HOI_ROOT existe pero no es un clone (p. ej. solo checkpoints vacíos); se limpia"
      rm -rf "$HOI_ROOT"
    fi
  fi
  log "clonando HOI-DETR → $HOI_ROOT"
  git clone --depth 1 "$HOI_REPO" "$HOI_ROOT"
}

ensure_hoi_repo
mkdir -p "$(dirname "$CKPT")"

min_ckpt_bytes=5000000000
if [[ -f "$CKPT" ]] && [[ "$(stat -c%s "$CKPT" 2>/dev/null || echo 0)" -gt "$min_ckpt_bytes" ]]; then
  log "checkpoint ya presente: $CKPT"
else
  log "descargando epoch_5.pth (~5.5 GiB) → $CKPT"
  if command -v aria2c >/dev/null; then
    aria2c -c -x 16 -s 16 -k 1M --file-allocation=none \
      -d "$(dirname "$CKPT")" -o "$(basename "$CKPT")" "$CKPT_URL"
  elif command -v wget >/dev/null; then
    wget -c -O "$CKPT" "$CKPT_URL"
  else
    curl -L -C - -o "$CKPT" "$CKPT_URL"
  fi
fi

if [[ ! -x "$MINIFORGE/bin/conda" ]]; then
  if [[ -d "$MINIFORGE" ]]; then
    log "Miniforge incompleto en $MINIFORGE; se borra y se reinstala"
    rm -rf "$MINIFORGE"
  fi
  log "instalando Miniforge3 → $MINIFORGE"
  build_dir="$PERSIST/build"
  mkdir -p "$build_dir"
  installer="$build_dir/Miniforge3-Linux-x86_64.sh"
  curl -fsSL "$MINIFORGE_INSTALLER" -o "$installer"
  if ! head -1 "$installer" | grep -qE 'bash|sh'; then
    log "ERROR: descarga Miniforge inválida (¿proxy/HTML?)"
    rm -f "$installer"
    exit 1
  fi
  chmod +x "$installer"
  # Debe invocarse como proceso hijo de bash, nunca con source.
  /bin/bash "$installer" -b -p "$MINIFORGE"
  [[ -x "$MINIFORGE/bin/conda" ]] || { log "ERROR: conda no quedó instalado"; exit 1; }
fi

# shellcheck disable=SC1091
source "$MINIFORGE/etc/profile.d/conda.sh"

if [[ ! -x "$PYTHON" ]]; then
  log "creando entorno conda $ENV_NAME (python 3.10)"
  conda create -n "$ENV_NAME" python=3.10 -y
fi
conda activate "$ENV_NAME"

if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  log "PyTorch CUDA 12.8 (GPU obligatoria)"
  pip install --no-cache-dir "numpy<2"
  pip install --no-cache-dir torch torchvision \
    --index-url https://download.pytorch.org/whl/cu128
  pip install --no-cache-dir \
    'scipy<1.13' opencv-python-headless==4.8.0.76 \
    timm fairscale==0.4.13 yapf==0.40.1 pycocotools ninja psutil packaging
fi

if ! python -c "import mmcv; from mmcv.ops import RoIPool" 2>/dev/null; then
  log "compilando mmcv v1.7.2 (MAX_JOBS=${MMCV_MAX_JOBS:-4}; log en $PERSIST/build/mmcv_build.log)…"
  /bin/bash /opt/har_v2/object_detection/service/install_mmcv_codetr.sh
fi

if ! python -c "import mmdet" 2>/dev/null; then
  log "instalando mmdet 2.25.3"
  pip install --no-cache-dir openmim
  mim install "mmdet==2.25.3" 2>/dev/null || pip install --no-cache-dir "mmdet==2.25.3"
fi

mmdet_init="$MINIFORGE/envs/$ENV_NAME/lib/python3.10/site-packages/mmdet/__init__.py"
if [[ -f "$mmdet_init" ]]; then
  python <<PY
import re
p = "$mmdet_init"
text = open(p, encoding="utf-8").read()
new = re.sub(
    r"\s*and mmcv_version <= digit_version\(mmcv_maximum_version\)",
    "",
    text,
)
new = re.sub(
    r"\s*and mmcv_version < digit_version\(mmcv_maximum_version\)",
    "",
    new,
)
if new != text:
    open(p, "w", encoding="utf-8").write(new)
PY
fi

if ! PYTHONPATH="$HOI_ROOT:$HOI_ROOT/demo${PYTHONPATH:+:$PYTHONPATH}" python -c "import projects" 2>/dev/null; then
  log "setup.py develop en $HOI_ROOT (legacy editable; pip -e no soporta PEP 660 aquí)"
  pushd "$HOI_ROOT" >/dev/null
  python setup.py develop
  popd >/dev/null
fi

python -c "import torch; assert torch.cuda.is_available(), 'CUDA no disponible en el contenedor'"
python -c "import mmcv, mmdet; print('mmcv', mmcv.__version__, 'mmdet', mmdet.__version__)"

mkdir -p "$(dirname "$STAMP")"
date -Iseconds >"$STAMP"
log "bootstrap completo — HOI_DETR_PYTHON=$PYTHON"