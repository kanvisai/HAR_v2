#!/usr/bin/env bash
# Build mmcv 1.7.2 inside the codetr env (already activated). Requires CUDA devel + GPU driver.
set -euo pipefail

PERSIST="${KANVIS_HARHOI_PERSIST:-/opt/kanvis-harhoi-persist}"
mmcv_dir="${PERSIST}/build/mmcv"

if python -c "import mmcv; from mmcv.ops import RoIPool" 2>/dev/null; then
  echo "[mmcv] ya instalado $(python -c 'import mmcv; print(mmcv.__version__)')"
  exit 0
fi

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

pip install --no-cache-dir --force-reinstall "setuptools==60.2.0"
pip install --no-cache-dir "numpy<2" "scipy<1.13"

if ! command -v nvcc >/dev/null; then
  echo "[mmcv] ERROR: nvcc no está en PATH (¿imagen cuda-devel?)" >&2
  exit 1
fi
nvcc --version | head -3 >&2 || true

# RTX 5090 / Blackwell (sm_120). PTX fallback helps si el toolkit es algo distinto a torch cu128.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0+PTX}"
export MMCV_WITH_OPS=1
export FORCE_CUDA=1
export MAX_JOBS="${MMCV_MAX_JOBS:-4}"

rm -rf "$mmcv_dir"
git clone --branch v1.7.2 --depth 1 https://github.com/open-mmlab/mmcv.git "$mmcv_dir"
pushd "$mmcv_dir" >/dev/null
pip install --no-cache-dir ninja psutil packaging
pip install --no-cache-dir -r requirements/build.txt 2>/dev/null || true
pip install --no-cache-dir -r requirements/optional.txt 2>/dev/null || true

logfile="${PERSIST}/build/mmcv_build.log"
mkdir -p "$(dirname "$logfile")"
if ! MMCV_WITH_OPS=1 python setup.py develop >"$logfile" 2>&1; then
  echo "[mmcv] ERROR compilando — últimas líneas:" >&2
  tail -60 "$logfile" >&2
  cp -f "$logfile" "${PERSIST}/build/mmcv_compile_fail.log" 2>/dev/null || true
  exit 1
fi
popd >/dev/null

python -c "import mmcv; from mmcv.ops import RoIPool; print('[mmcv] ok', mmcv.__version__)"