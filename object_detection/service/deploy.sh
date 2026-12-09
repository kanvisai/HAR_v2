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
  smoke <sesión> <chunk>   Prueba MinIO real (gRPC dentro del contenedor en marcha)
  smoke --on-host ...      Igual pero con python3 del host (requiere pip install grpcio)
  smoke-local           pytest sin MinIO (4 tests en memoria)
  smoke-docker          smoke-local dentro de la imagen (sin MinIO)

Variables (en .env):
  MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY, MINIO_SECURE
  KANVIS_MINIO_BUCKET, KANVIS_SESSION_PREFIX_TEMPLATE (default sessions/{id})
  KANVIS_HARHOI_DATA_VOLUME (volumen Docker para HOI-DETR + Miniforge + checkpoint)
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

cmd_up() {
  local do_build=0
  if [[ "${1:-}" == "--build" ]]; then
    do_build=1
  fi
  need_minio_env
  DATA_VOL="${KANVIS_HARHOI_DATA_VOLUME:-kanvis-harhoi-data}"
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
    -e KANVIS_HARHOI_PERSIST=/opt/kanvis-harhoi-persist
    -e HOI_DETR_DEVICE=cuda:0
    -e KANVIS_HAND_PORT=50051
    -e TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
    -v "${DATA_VOL}:/opt/kanvis-harhoi-persist"
  )
  run_args+=("$IMAGE")
  echo "==> docker ${run_args[*]}"
  docker "${run_args[@]}"
  echo "==> escuchando en 127.0.0.1:${PORT}"
  echo "    la 1ª vez el entrypoint clona HOI-DETR, baja ~5.5 GB y compila mmcv: ./deploy.sh logs"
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
  local on_host=0
  if [[ "${1:-}" == "--on-host" ]]; then
    on_host=1
    shift
  fi
  if [[ $# -lt 2 ]]; then
    echo "Uso: $(basename "$0") smoke [--on-host] <session_id|prefijo> <chunk_003>" >&2
    exit 2
  fi
  export KANVIS_MINIO_BUCKET="${KANVIS_MINIO_BUCKET:-kanvis-chunks}"
  export KANVIS_SESSION_PREFIX_TEMPLATE="${KANVIS_SESSION_PREFIX_TEMPLATE:-sessions/{id}}"
  local smoke_args=(--host 127.0.0.1 --port 50051 "$1" "$2" "${@:3}")

  if [[ "$on_host" -eq 1 ]]; then
    export KANVIS_HARHOI_PORT="$PORT"
    PYTHON="${SMOKE_PYTHON:-python3}"
    if ! "$PYTHON" -c "import grpc" 2>/dev/null; then
      echo "ERROR: hace falta grpcio en el host (pip install grpcio) o quita --on-host" >&2
      exit 1
    fi
    "$PYTHON" "$SERVICE_DIR/smoke_minio.py" --host 127.0.0.1 --port "$PORT" "$1" "$2" "${@:3}"
    return
  fi

  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "ERROR: $CONTAINER no está en marcha — ./deploy.sh up" >&2
    exit 1
  fi
  echo "==> smoke vía docker exec $CONTAINER (gRPC 127.0.0.1:50051)"
  docker exec \
    -e KANVIS_MINIO_BUCKET \
    -e KANVIS_SESSION_PREFIX_TEMPLATE \
    "$CONTAINER" \
    python3 /opt/har_v2/object_detection/service/smoke_minio.py \
    "${smoke_args[@]}"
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