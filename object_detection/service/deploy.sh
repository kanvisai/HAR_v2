#!/usr/bin/env bash
# Arranca el contenedor kanvis-harhoi y lanza smokes.
#
#   cd object_detection/service
#   cp .env.example .env    # rellena MinIO + rutas HOI-DETR
#   ./deploy.sh up
#   ./deploy.sh smoke <session_id> chunk_003
#   ./deploy.sh smoke-local
#   ./deploy.sh down
set -euo pipefail

SERVICE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SERVICE_DIR/../.." && pwd)"
OD="$REPO_ROOT/object_detection"
ENV_FILE="$SERVICE_DIR/.env"

if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  set -a
  source "$ENV_FILE"
  set +a
fi

IMAGE="${KANVIS_HARHOI_IMAGE:-${KANVIS_HAND_IMAGE:-kanvis-harhoi:1.0.0}}"
PORT="${KANVIS_HARHOI_PORT:-${KANVIS_HAND_PORT:-55551}}"
CONTAINER="${KANVIS_HARHOI_CONTAINER:-${KANVIS_HAND_CONTAINER:-kanvis-harhoi}}"
DOCKERFILE="$SERVICE_DIR/Dockerfile"

usage() {
  cat <<EOF
Uso: $(basename "$0") <comando> [args]

Comandos:
  up [--build]          Construye (si --build o no hay imagen) y arranca en segundo plano
  down                  Para y elimina el contenedor
  restart [--build]     down + up
  status                Estado del contenedor
  logs                  docker logs -f
  smoke <sesión> <chunk>   Prueba MinIO real vía gRPC (ej. ./deploy.sh smoke 6f0c2a chunk_003)
  smoke-local           pytest sin MinIO (4 tests en memoria)
  smoke-docker          smoke-local dentro de la imagen (sin MinIO)

Variables (en .env):
  MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY, MINIO_SECURE
  HOI_DETR_HOST_ROOT, HOI_DETR_HOST_PYTHON_PREFIX
  KANVIS_MINIO_BUCKET, KANVIS_SESSION_PREFIX_TEMPLATE (default sessions/{id})
EOF
}

need_minio_env() {
  local miss=0
  for v in MINIO_ENDPOINT MINIO_ACCESS_KEY MINIO_SECRET_KEY; do
    if [[ -z "${!v:-}" ]]; then
      echo "ERROR: falta $v en .env" >&2
      miss=1
    fi
  done
  [[ "$miss" -eq 0 ]] || exit 1
}

need_hoi_mounts() {
  if [[ -z "${HOI_DETR_HOST_ROOT:-}" ]] || [[ ! -d "${HOI_DETR_HOST_ROOT}" ]]; then
    echo "AVISO: HOI_DETR_HOST_ROOT no existe — RunHarV3 sí, RunTheftFilter fallará sin HOI." >&2
  fi
  if [[ -z "${HOI_DETR_HOST_PYTHON_PREFIX:-}" ]] || [[ ! -x "${HOI_DETR_HOST_PYTHON_PREFIX}/bin/python" ]]; then
    echo "AVISO: HOI_DETR_HOST_PYTHON_PREFIX sin bin/python — HOI no arrancará." >&2
  fi
}

cmd_up() {
  local do_build=0
  if [[ "${1:-}" == "--build" ]]; then
    do_build=1
  fi
  need_minio_env
  need_hoi_mounts
  if [[ "$do_build" -eq 1 ]] || ! docker image inspect "$IMAGE" &>/dev/null; then
    echo "==> docker build $IMAGE"
    docker build -f "$DOCKERFILE" -t "$IMAGE" "$REPO_ROOT"
  fi
  if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "==> contenedor $CONTAINER ya existe; para y recrea"
    docker rm -f "$CONTAINER" >/dev/null
  fi
  local -a run_args=(
    run -d
    --name "$CONTAINER"
    --gpus all
    -p "${PORT}:50051"
    -e MINIO_ENDPOINT
    -e MINIO_ACCESS_KEY
    -e MINIO_SECRET_KEY
    -e "MINIO_SECURE=${MINIO_SECURE:-0}"
    -e HOI_DETR_ROOT=/opt/HOI-DETR
    -e HOI_DETR_CHECKPOINT=/opt/HOI-DETR/checkpoints/epoch_5.pth
    -e HOI_DETR_PYTHON=/opt/hoi-python/bin/python
    -e HOI_DETR_DEVICE=cuda:0
    -e KANVIS_HAND_PORT=50051
  )
  if [[ -n "${HOI_DETR_HOST_ROOT:-}" ]] && [[ -d "${HOI_DETR_HOST_ROOT}" ]]; then
    run_args+=(-v "${HOI_DETR_HOST_ROOT}:/opt/HOI-DETR:ro")
  fi
  if [[ -n "${HOI_DETR_HOST_PYTHON_PREFIX:-}" ]] && [[ -d "${HOI_DETR_HOST_PYTHON_PREFIX}" ]]; then
    run_args+=(-v "${HOI_DETR_HOST_PYTHON_PREFIX}:/opt/hoi-python:ro")
  fi
  run_args+=("$IMAGE")
  echo "==> docker ${run_args[*]}"
  docker "${run_args[@]}"
  echo "==> escuchando en 127.0.0.1:${PORT}"
  echo "    prueba: ./deploy.sh smoke <session_id> chunk_003"
}

cmd_down() {
  docker rm -f "$CONTAINER" 2>/dev/null || true
  echo "==> $CONTAINER detenido"
}

cmd_status() {
  docker ps -a --filter "name=^${CONTAINER}$" --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}' || true
}

cmd_logs() {
  docker logs -f "$CONTAINER"
}

cmd_smoke() {
  if [[ $# -lt 2 ]]; then
    echo "Uso: $(basename "$0") smoke <session_id|prefijo> <chunk_003>" >&2
    exit 2
  fi
  export KANVIS_HAND_HOST="${KANVIS_HAND_HOST:-127.0.0.1}"
  export KANVIS_HAND_PORT="$PORT"
  export KANVIS_MINIO_BUCKET="${KANVIS_MINIO_BUCKET:-pilot}"
  PYTHON="${SMOKE_PYTHON:-python3}"
  if ! "$PYTHON" -c "import grpc" 2>/dev/null; then
    echo "ERROR: hace falta grpcio en el host para smoke (pip install grpcio)" >&2
    exit 1
  fi
  "$PYTHON" "$SERVICE_DIR/smoke_minio.py" "$1" "$2" "${@:3}"
}

cmd_smoke_local() {
  cd "$OD"
  python3 -m pytest tests/test_hand_service_smoke.py -q --tb=short
}

cmd_smoke_docker() {
  if ! docker image inspect "$IMAGE" &>/dev/null; then
    echo "ERROR: no hay imagen $IMAGE — ejecuta ./deploy.sh up --build" >&2
    exit 1
  fi
  docker run --rm --entrypoint python3 "$IMAGE" -m pytest \
    /opt/har_v2/object_detection/tests/test_hand_service_smoke.py -q --tb=short
}

case "${1:-}" in
  up) shift; cmd_up "$@" ;;
  down) cmd_down ;;
  restart) shift; cmd_down; cmd_up "${1:-}" ;;
  status) cmd_status ;;
  logs) cmd_logs ;;
  smoke) shift; cmd_smoke "$@" ;;
  smoke-local) cmd_smoke_local ;;
  smoke-docker) cmd_smoke_docker ;;
  -h|--help|help|"") usage ;;
  *)
    echo "Comando desconocido: $1" >&2
    usage
    exit 2
    ;;
esac