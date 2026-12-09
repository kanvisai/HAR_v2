#!/usr/bin/env bash
# Comprobaciones dentro del contenedor (llamado por deploy.sh).
set -euo pipefail
PERSIST="${KANVIS_HARHOI_PERSIST:-/opt/kanvis-harhoi-persist}"
HOI="$PERSIST/HOI-DETR"
PY="$PERSIST/miniforge3/envs/codetr/bin/python"
STAMP="$PERSIST/miniforge3/envs/codetr/.kanvis_hoi_stack_ready"
CKPT="$HOI/checkpoints/epoch_5.pth"
min_ckpt=5000000000

fail() { echo "verify: $*" >&2; exit 1; }

[[ -x "$PY" ]] || fail "falta $PY"
[[ -f "$STAMP" ]] || fail "falta stamp de bootstrap"
[[ -d "$HOI/.git" ]] || fail "falta clone HOI-DETR"
sz=$(stat -c%s "$CKPT" 2>/dev/null || echo 0)
[[ "$sz" -gt "$min_ckpt" ]] || fail "checkpoint incompleto ($sz bytes)"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'sin CUDA'" || fail "CUDA"
"$PY" -c "import mmcv, mmdet" || fail "mmcv/mmdet"
python3 -c "
import grpc
ch = grpc.insecure_channel('127.0.0.1:50051')
grpc.channel_ready_future(ch).result(timeout=10)
" || fail "gRPC no responde en :50051"
echo "verify: ok"