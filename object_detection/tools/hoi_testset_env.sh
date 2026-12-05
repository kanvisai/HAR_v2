# shellcheck shell=bash
# Source from preflight/experiment wrappers:  source "$(dirname "$0")/hoi_testset_env.sh"
HOI_TESTSET_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HOI_TESTSET_ROOT

PYTHON_RUN="${HAR_PYTHON:-$HOI_TESTSET_ROOT/../har/.venv/bin/python3}"
if [[ ! -x "$PYTHON_RUN" ]]; then
  PYTHON_RUN="${PYTHON_RUN%.venv/bin/python3}/.venv/bin/python3"
fi
if [[ ! -x "$PYTHON_RUN" ]] && command -v python3 >/dev/null; then
  PYTHON_RUN="$(command -v python3)"
fi
export HOI_TESTSET_PYTHON="$PYTHON_RUN"

export HOI_DETR_ROOT="${HOI_DETR_ROOT:-$HOI_TESTSET_ROOT/third_party/HOI-DETR}"
export HOI_DETR_CHECKPOINT="${HOI_DETR_CHECKPOINT:-$HOI_DETR_ROOT/checkpoints/epoch_5.pth}"
if [[ -z "${HOI_DETR_PYTHON:-}" ]]; then
  for cand in \
    "$HOME/miniforge3/envs/codetr/bin/python" \
    "$HOME/mambaforge/envs/codetr/bin/python" \
    "$HOME/miniconda3/envs/codetr/bin/python" \
    "$HOME/miniforge3/envs/hoi_detr/bin/python"; do
    if [[ -x "$cand" ]]; then
      export HOI_DETR_PYTHON="$cand"
      break
    fi
  done
fi
export HOI_DETR_PYTHON="${HOI_DETR_PYTHON:-}"

# YOLO26s-pose en object_detection/model_weights/ (setup_yolo26_pose.py una vez)
MW="${HOI_TESTSET_ROOT}/model_weights"
export YOLO_POSE_MODEL="${YOLO_POSE_MODEL:-$MW/yolo26s-pose.pt}"
export YOLO_POSE_ONNX="${YOLO_POSE_ONNX:-$MW/yolo26s-pose.onnx}"
export YOLO_POSE_ENGINE="${YOLO_POSE_ENGINE:-$MW/yolo26s-pose.engine}"
export HANDOBJ_POSE_CACHE_DIR="${HANDOBJ_POSE_CACHE_DIR:-}"

ensure_yolo_pose_weights() {
  if [[ -f "$YOLO_POSE_ENGINE" ]]; then
    return 0
  fi
  echo "YOLO: building model_weights (pt→onnx→engine), first run only…"
  "$HOI_TESTSET_PYTHON" "$HOI_TESTSET_ROOT/tools/setup_yolo26_pose.py" --device "${YOLO_EXPORT_DEVICE:-0}"
}

hoi_testset_check_env() {
  local err=0
  if [[ ! -x "$HOI_TESTSET_PYTHON" ]]; then
    echo "ERROR: HAR python not found: $HOI_TESTSET_PYTHON" >&2
    err=1
  fi
  if [[ ! -d "$HOI_DETR_ROOT/mmdet" ]]; then
    echo "ERROR: HOI-DETR repo missing under HOI_DETR_ROOT=$HOI_DETR_ROOT" >&2
    err=1
  fi
  if [[ ! -f "$HOI_DETR_CHECKPOINT" ]]; then
    echo "ERROR: checkpoint missing: $HOI_DETR_CHECKPOINT" >&2
    err=1
  fi
  if [[ -z "$HOI_DETR_PYTHON" ]] || [[ ! -x "$HOI_DETR_PYTHON" ]]; then
    echo "ERROR: HOI_DETR_PYTHON not set or not executable (conda env codetr?)" >&2
    err=1
  fi
  return "$err"
}