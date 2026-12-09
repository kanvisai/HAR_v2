#!/usr/bin/env bash
set -euo pipefail
BOOT="/opt/har_v2/object_detection/service/ensure_hoi_stack.sh"
if [[ "${KANVIS_SKIP_HOI_BOOTSTRAP:-0}" != "1" ]]; then
  "$BOOT"
fi
export HOI_DETR_ROOT="${HOI_DETR_ROOT:-/opt/kanvis-harhoi-persist/HOI-DETR}"
export HOI_DETR_CHECKPOINT="${HOI_DETR_CHECKPOINT:-$HOI_DETR_ROOT/checkpoints/epoch_5.pth}"
export MINIFORGE_ROOT="${MINIFORGE_ROOT:-/opt/kanvis-harhoi-persist/miniforge3}"
export HOI_DETR_PYTHON="${HOI_DETR_PYTHON:-$MINIFORGE_ROOT/envs/codetr/bin/python}"
export HOI_DETR_DEVICE="${HOI_DETR_DEVICE:-cuda:0}"
exec "$@"