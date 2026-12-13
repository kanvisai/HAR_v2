#!/usr/bin/env bash
# Regenera stubs tras editar proto/kanvis_hand.proto (desde object_detection/service).
set -euo pipefail
cd "$(dirname "$0")"
python3 -m grpc_tools.protoc -I proto --python_out=. --grpc_python_out=. proto/kanvis_hand.proto
# protoc emite import plano; el paquete es service.*
sed -i 's/^import kanvis_hand_pb2/from service import kanvis_hand_pb2/' kanvis_hand_pb2_grpc.py
echo "OK: kanvis_hand_pb2.py + kanvis_hand_pb2_grpc.py"