#!/usr/bin/env bash
# Visor theft_filter_minio_viewer_tk en Docker (desde service/, tras ./deploy.sh up).
#
#   ./run_theft_viewer_docker.sh              # imagen ligera (recomendado)
#   ./run_theft_viewer_docker.sh --build
#   ./run_theft_viewer_docker.sh --in-service # Tk en kanvis-harhoi (KANVIS_MOUNT_X11=1)
#
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE=client
ARGS=()
for arg in "$@"; do
  case "$arg" in
    --in-service) MODE=in_service ;;
    *) ARGS+=("$arg") ;;
  esac
done
if [[ "$MODE" == "in_service" ]]; then
  exec "$HERE/deploy.sh" theft-viewer
fi
exec "$HERE/deploy.sh" theft-viewer-client "${ARGS[@]}"