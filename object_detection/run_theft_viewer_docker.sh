#!/usr/bin/env bash
# Visor theft_filter_minio_viewer_tk en Docker (sin pip/grpc en el host).
#
#   cd object_detection
#   ./run_theft_viewer_docker.sh              # imagen ligera + gRPC en kanvis-harhoi
#   ./run_theft_viewer_docker.sh --build      # reconstruir imagen del visor
#   ./run_theft_viewer_docker.sh --in-service # Tk dentro del contenedor GPU (KANVIS_MOUNT_X11=1)
#
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE="$ROOT/service"
MODE=client
ARGS=()
for arg in "$@"; do
  case "$arg" in
    --in-service) MODE=in_service ;;
    *) ARGS+=("$arg") ;;
  esac
done
if [[ "$MODE" == "in_service" ]]; then
  exec "$SERVICE/deploy.sh" theft-viewer
fi
exec "$SERVICE/deploy.sh" theft-viewer-client "${ARGS[@]}"