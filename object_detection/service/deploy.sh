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
  up [--build] [--no-wait]   Build, arranca y espera bootstrap + gRPC (1ª vez: clone + pesos + mmcv)
  down                  Para y elimina el contenedor
  restart [--build]     down + up
  status                Estado del contenedor
  logs                  docker logs -f
  verify                Comprueba contenedor + HOI + gRPC (sin llamar a MinIO)
  recover-miniforge     Borra Miniforge a medias en el volumen y relanza up
  recover-mmcv            Borra build de mmcv fallido y relanza up (conserva checkpoint)
  smoke <sesión> <chunk>   Prueba MinIO real (gRPC dentro del contenedor en marcha)
  smoke --on-host ...      Igual pero con python3 del host (requiere pip install grpcio)
  minio-ls <sesión> [--chunk chunk_NNN]  Lista claves/chunks (mismo MinIO que el contenedor)
  pose-diagnose <sesión> [--chunk chunk_NNN] [--frame N]  Baja chunk de MinIO y diagnostica pose↔JPEG
  hoi-ping                  Prueba arranque del worker HOI-DETR (GPU, una vez)
  smoke-local           pytest sin MinIO (4 tests en memoria)
  smoke-docker          smoke-local dentro de la imagen (sin MinIO)
  theft-viewer          Visor Tk dentro del contenedor kanvis-harhoi (requiere KANVIS_MOUNT_X11=1 en up)
  theft-viewer-client [--build]  Visor Tk en imagen ligera; gRPC en 127.0.0.1:\$PORT (sin pip en el host)
  theft-session <sesión> [--chunk chunk_NNN]  Mismo pipeline sin GUI (SSH; tiempo real en stdout)

Variables (en .env):
  MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY, MINIO_SECURE
  KANVIS_MINIO_BUCKET, KANVIS_SESSION_SEARCH_ROOT (default sessions/cliente-demo)
  KANVIS_HARHOI_DATA_VOLUME (volumen Docker para HOI-DETR + Miniforge + checkpoint)
  KANVIS_MOUNT_X11=1       (solo theft-viewer: monta X11 en kanvis-harhoi)
  KANVIS_MOUNT_OD_SRC=1    (theft-viewer-client: monta object_detection del host, sin rebuild)
  KANVIS_THEFT_VIEWER_IMAGE  (default kanvis-theft-viewer:1.0.0)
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

# Copia Xauthority al contenedor en formato que aceptan clientes X fuera del namespace de red del host (Docker).
copy_xauthority_to_container() {
  local container="$1"
  local xauth_host="${XAUTHORITY:-$HOME/.Xauthority}"
  local dest="/tmp/.kanvis_xauthority"
  local merged
  merged="$(mktemp)"
  chmod 600 "$merged"
  : >"$merged"
  if [[ ! -f "$xauth_host" ]]; then
    rm -f "$merged"
    echo "ERROR: no existe $xauth_host (necesario para Tk en Docker)" >&2
    return 1
  fi
  if command -v xauth >/dev/null 2>&1 && [[ -n "${DISPLAY:-}" ]]; then
    xauth nlist "$DISPLAY" 2>/dev/null | sed -e 's/^..../ffff/' | xauth -f "$merged" nmerge - 2>/dev/null || true
  fi
  if ! xauth -f "$merged" list 2>/dev/null | grep -q .; then
    cp "$xauth_host" "$merged"
  fi
  docker cp "$merged" "$container:$dest" >/dev/null
  docker exec "$container" chmod 600 "$dest" 2>/dev/null || true
  rm -f "$merged"
}

# Xauthority en archivo temporal (theft-viewer-client monta el fichero en el contenedor).
write_xauthority_temp() {
  local xauth_host="${XAUTHORITY:-$HOME/.Xauthority}"
  local merged
  merged="$(mktemp)"
  chmod 600 "$merged"
  : >"$merged"
  if [[ ! -f "$xauth_host" ]]; then
    rm -f "$merged"
    echo "ERROR: no existe $xauth_host (necesario para Tk en Docker)" >&2
    return 1
  fi
  if command -v xauth >/dev/null 2>&1 && [[ -n "${DISPLAY:-}" ]]; then
    xauth nlist "$DISPLAY" 2>/dev/null | sed -e 's/^..../ffff/' | xauth -f "$merged" nmerge - 2>/dev/null || true
  fi
  if ! xauth -f "$merged" list 2>/dev/null | grep -q .; then
    cp "$xauth_host" "$merged"
  fi
  printf '%s' "$merged"
}

require_display_for_tk() {
  if [[ -z "${DISPLAY:-}" ]]; then
    echo "ERROR: DISPLAY vacío." >&2
    echo "  VNC/escritorio: echo \$DISPLAY  (suele ser :1, no :0)" >&2
    echo "  SSH con GUI: ssh -X … y xhost +si:localuser:\$(whoami) si hace falta" >&2
    return 1
  fi
  return 0
}

# Variables de .env que deben llegar al proceso gRPC (docker restart no basta; hace falta recrear contenedor).
HOI_TUNING_ENV_VARS=(
  HOI_DETR_BATCH_SIZE
  HOI_DETR_GPU_BATCH
  HOI_DETR_GPU_BATCH_MAX
  HOI_DETR_FP16
  HOI_DETR_CROP_PX
  HOI_DETR_IN_FLIGHT
  HOI_DETR_ASYNC_PIPELINE
  HOI_DETR_FRAME_STRIDE
  HOI_DETR_MIN_WRIST_CONF
  HOI_DETR_MIN_ELBOW_CONF
  HOI_DETR_IPC_JPEG
  KANVIS_HOI_WARMUP_INFER
  KANVIS_SKIP_HOI_WARMUP
  PYTORCH_CUDA_ALLOC_CONF
  THEFT_FILTER_HOLD_CONFIRM_S
  THEFT_FILTER_SINGLE_FRAME_HOLD_MIN
  THEFT_FILTER_EMPTY_CONFIRM_AFTER_HOLD_S
  THEFT_FILTER_MIN_CHUNK_DURATION_S
  THEFT_FILTER_JSON_DETAIL
  THEFT_FILTER_CONCEALMENT_CHAIN
  HAR_V3_GAIT_HARD_VETO
  HAR_V3_GAIT_SOFT_HIGH
  HAR_V3_GAIT_ROI_VETO
  HAR_V3_AXIS_TUCK
  HAR_V3_AXIS_TUCK_DEEP
  HAR_V3_TORSO_ROI_MARGIN
  HAR_V3_USE_BODY_GEOM
)

append_hoi_tuning_env() {
  local -n _args=$1
  local key val
  for key in "${HOI_TUNING_ENV_VARS[@]}"; do
    val="${!key:-}"
    if [[ -n "$val" ]]; then
      _args+=(-e "${key}=${val}")
    fi
  done
}

wait_for_container_ready() {
  local timeout="${KANVIS_DEPLOY_TIMEOUT_SEC:-7200}"
  local start
  start=$(date +%s)
  local last_line=""
  echo "==> esperando bootstrap HOI-DETR + arranque gRPC (máx. ${timeout}s; 1ª vez puede tardar mucho)…"
  while true; do
    if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
      echo "ERROR: el contenedor se ha parado. Últimos logs:" >&2
      docker logs --tail 50 "$CONTAINER" 2>&1 || true
      return 1
    fi
    if docker logs "$CONTAINER" 2>&1 | grep -q "kanvis-harhoi listening"; then
      echo "==> servicio gRPC arriba"
      return 0
    fi
    local line
    line=$(docker logs "$CONTAINER" 2>&1 | grep -E '\[bootstrap\]|kanvis-harhoi' | tail -1 || true)
    # warm-up HOI (~15s GPU) aparece como "kanvis-harhoi hoi warmup" antes de "listening"
    if [[ -n "$line" && "$line" != "$last_line" ]]; then
      echo "    $line"
      last_line="$line"
    fi
    if (( $(date +%s) - start > timeout )); then
      echo "ERROR: timeout (${timeout}s). Sigue en segundo plano; revisa ./deploy.sh logs" >&2
      return 1
    fi
    sleep 10
  done
}

print_verify_report() {
  echo ""
  echo "=== Comprobación del deploy ==="
  local fail=0
  report() {
    local label="$1"
    local code="$2"
    if [[ "$code" -eq 0 ]]; then
      echo "  OK   $label"
    else
      echo "  FAIL $label"
      fail=$((fail + 1))
    fi
  }
  docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"
  report "contenedor $CONTAINER en ejecución" $?

  if docker exec "$CONTAINER" test -f /opt/kanvis-harhoi-persist/miniforge3/envs/codetr/.kanvis_hoi_stack_ready; then
    report "bootstrap HOI (stamp)" 0
  else
    report "bootstrap HOI (stamp)" 1
  fi

  if docker exec "$CONTAINER" grep -q 'frame_stride' /opt/har_v2/object_detection/theft_filter/run.py 2>/dev/null; then
    report "código theft_filter (frame_stride)" 0
  else
    report "código theft_filter (frame_stride); ejecuta up --build tras git pull" 1
  fi
  local stride_env fps16
  stride_env=$(docker exec "$CONTAINER" printenv HOI_DETR_FRAME_STRIDE 2>/dev/null || true)
  fps16=$(docker exec "$CONTAINER" printenv HOI_DETR_FP16 2>/dev/null || true)
  echo "  info   HOI_DETR_FRAME_STRIDE=${stride_env:-<unset>} HOI_DETR_FP16=${fps16:-<unset>}"

  if docker exec "$CONTAINER" bash -c '[[ $(stat -c%s /opt/kanvis-harhoi-persist/HOI-DETR/checkpoints/epoch_5.pth 2>/dev/null || echo 0) -gt 5000000000 ]]'; then
    report "checkpoint epoch_5.pth (~5.5 GiB)" 0
  else
    report "checkpoint epoch_5.pth (~5.5 GiB)" 1
  fi

  if docker exec "$CONTAINER" /opt/kanvis-harhoi-persist/miniforge3/envs/codetr/bin/python \
    -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    report "PyTorch + CUDA (codetr)" 0
  else
    report "PyTorch + CUDA (codetr)" 1
  fi

  if docker exec "$CONTAINER" /opt/kanvis-harhoi-persist/miniforge3/envs/codetr/bin/python \
    -c "import mmcv, mmdet" 2>/dev/null; then
    report "mmcv + mmdet" 0
  else
    report "mmcv + mmdet" 1
  fi

  if docker exec "$CONTAINER" /opt/har_v2/object_detection/service/verify_ready.sh >/dev/null 2>&1; then
    report "gRPC interno :50051" 0
  else
    report "gRPC interno :50051" 1
  fi

  if docker logs "$CONTAINER" 2>&1 | grep -q 'kanvis-harhoi hoi warmup device='; then
    report "HOI precalentado (modelo en GPU)" 0
  elif docker exec "$CONTAINER" env | grep -q '^KANVIS_SKIP_HOI_WARMUP=1'; then
    report "HOI precalentado (omitido KANVIS_SKIP_HOI_WARMUP)" 0
  else
    report "HOI precalentado (modelo en GPU)" 1
  fi

  echo ""
  if [[ "$fail" -eq 0 ]]; then
    echo "Deploy correcto. gRPC en el host: 127.0.0.1:${PORT}"
    echo "  ./deploy.sh smoke <session_id> chunk_003"
    echo "  ./run_theft_viewer_docker.sh [--build]   # visor Tk (DISPLAY en VNC)"
    echo "  ./deploy.sh theft-viewer-client [--build]  # equivalente"
    return 0
  fi
  echo "$fail comprobación(es) fallida(s). Ver: ./deploy.sh logs" >&2
  return 1
}

cmd_up() {
  local do_build=0
  local no_wait=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --build) do_build=1 ;;
      --no-wait) no_wait=1 ;;
      *) echo "opción desconocida: $1" >&2; exit 2 ;;
    esac
    shift
  done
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
    -e "KANVIS_SESSION_SEARCH_ROOT=${KANVIS_SESSION_SEARCH_ROOT:-sessions/cliente-demo}"
    -v "${DATA_VOL}:/opt/kanvis-harhoi-persist"
  )
  if [[ "${KANVIS_MOUNT_X11:-0}" == "1" ]]; then
    run_args+=(-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix)
  fi
  append_hoi_tuning_env run_args
  run_args+=("$IMAGE")
  echo "==> docker ${run_args[*]}"
  docker "${run_args[@]}"
  if [[ "$no_wait" -eq 1 ]]; then
    echo "==> contenedor lanzado (--no-wait). Progreso: ./deploy.sh logs"
    return 0
  fi
  wait_for_container_ready
  print_verify_report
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

show_last_logs() {
  if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "--- últimos logs de $CONTAINER ---"
    docker logs --tail 40 "$CONTAINER" 2>&1 || true
    echo "---"
  fi
}

cmd_verify() {
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "ERROR: $CONTAINER no está en marcha (bootstrap falló o se paró)." >&2
    docker ps -a --filter "name=^${CONTAINER}$" --format '  estado: {{.Status}}' 2>/dev/null || true
    show_last_logs
    echo "  recuperar: git pull && ./deploy.sh recover-miniforge" >&2
    exit 1
  fi
  print_verify_report
}

cmd_recover_mmcv() {
  DATA_VOL="${KANVIS_HARHOI_DATA_VOLUME:-kanvis-harhoi-data}"
  echo "==> limpiando mmcv fallido + stamp (conserva checkpoint y miniforge)"
  docker rm -f "$CONTAINER" 2>/dev/null || true
  docker run --rm -v "${DATA_VOL}:/p" alpine sh -c \
    'rm -rf /p/build/mmcv /p/build/mmcv_build.log /p/build/mmcv_compile_fail.log; rm -f /p/miniforge3/envs/codetr/.kanvis_hoi_stack_ready'
  cmd_up "$@"
}

cmd_recover_miniforge() {
  DATA_VOL="${KANVIS_HARHOI_DATA_VOLUME:-kanvis-harhoi-data}"
  echo "==> borrando Miniforge incompleto en volumen $DATA_VOL (se conserva HOI-DETR + checkpoint)"
  docker rm -f "$CONTAINER" 2>/dev/null || true
  docker run --rm -v "${DATA_VOL}:/p" alpine sh -c 'rm -rf /p/miniforge3 /p/build/Miniforge3-Linux-x86_64.sh'
  cmd_up "$@"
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
  export KANVIS_SESSION_SEARCH_ROOT="${KANVIS_SESSION_SEARCH_ROOT:-sessions/cliente-demo}"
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
    -e KANVIS_SESSION_SEARCH_ROOT \
    "$CONTAINER" \
    python3 /opt/har_v2/object_detection/service/smoke_minio.py \
    "${smoke_args[@]}"
}

cmd_theft_viewer() {
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "ERROR: $CONTAINER no está en marcha — ./deploy.sh up" >&2
    exit 1
  fi
  require_display_for_tk || {
    echo "  En .env: KANVIS_MOUNT_X11=1  y  ./deploy.sh restart --build" >&2
    exit 1
  }
  if ! docker exec "$CONTAINER" test -S "/tmp/.X11-unix/X${DISPLAY#:}" 2>/dev/null; then
    echo "ERROR: el contenedor no ve el socket X11 para DISPLAY=$DISPLAY" >&2
    echo "  En service/.env: KANVIS_MOUNT_X11=1" >&2
    echo "  Luego: ./deploy.sh restart --build" >&2
    echo "  En el host (terminal VNC): ls -la /tmp/.X11-unix/" >&2
    exit 1
  fi
  copy_xauthority_to_container "$CONTAINER"
  local docker_uid docker_gid
  docker_uid="$(id -u)"
  docker_gid="$(id -g)"
  echo "==> theft-filter MinIO viewer (Tk) en $CONTAINER; DISPLAY=$DISPLAY; uid=$docker_uid; gRPC 127.0.0.1:50051"
  if ! docker exec \
    -u "${docker_uid}:${docker_gid}" \
    -e DISPLAY \
    -e XAUTHORITY=/tmp/.kanvis_xauthority \
    "$CONTAINER" \
    python3 -c "import tkinter as tk; tk.Tk().destroy()" 2>/dev/null; then
    echo "ERROR: Tk no conecta al display desde el contenedor." >&2
    echo "  Host (VNC): export DISPLAY=$DISPLAY; python3 -c \"import tkinter as tk; tk.Tk()\"" >&2
    echo "  En .env: KANVIS_MOUNT_X11=1  →  ./deploy.sh restart --build" >&2
    echo "  Si el socket OK pero sigue la auth: en esta terminal VNC ejecuta:" >&2
    echo "    xhost +si:localuser:$(whoami)" >&2
    exit 1
  fi
  docker exec -it \
    -u "${docker_uid}:${docker_gid}" \
    -e DISPLAY \
    -e XAUTHORITY=/tmp/.kanvis_xauthority \
    -e KANVIS_HAND_HOST=127.0.0.1 \
    -e KANVIS_HAND_PORT=50051 \
    -e MINIO_ENDPOINT \
    -e MINIO_ACCESS_KEY \
    -e MINIO_SECRET_KEY \
    -e "MINIO_SECURE=${MINIO_SECURE:-0}" \
    -e KANVIS_MINIO_BUCKET \
    -e KANVIS_SESSION_SEARCH_ROOT \
    "$CONTAINER" \
    python3 /opt/har_v2/object_detection/theft_filter_minio_viewer_tk.py
}

cmd_theft_viewer_client() {
  local do_build=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --build) do_build=1 ;;
      *)
        echo "Uso: $(basename "$0") theft-viewer-client [--build]" >&2
        exit 2
        ;;
    esac
    shift
  done
  need_minio_env
  require_display_for_tk || exit 1
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "ERROR: $CONTAINER no está en marcha — ./deploy.sh up  (el visor llama a gRPC en 127.0.0.1:${PORT})" >&2
    exit 1
  fi
  local viewer_image="${KANVIS_THEFT_VIEWER_IMAGE:-kanvis-theft-viewer:1.0.0}"
  local viewer_dockerfile="$SERVICE_DIR/Dockerfile.viewer"
  if [[ "$do_build" -eq 1 ]] || ! docker image inspect "$viewer_image" &>/dev/null; then
    echo "==> docker build $viewer_image (visor Tk, sin GPU)"
    docker build -f "$viewer_dockerfile" -t "$viewer_image" "$REPO_ROOT"
  fi
  local xauth_tmp
  xauth_tmp="$(write_xauthority_temp)" || exit 1
  trap 'rm -f "$xauth_tmp"' EXIT
  local docker_uid docker_gid
  docker_uid="$(id -u)"
  docker_gid="$(id -g)"
  echo "==> theft-filter MinIO viewer (imagen $viewer_image)"
  echo "    DISPLAY=$DISPLAY  gRPC=127.0.0.1:${PORT}  MinIO=$MINIO_ENDPOINT"
  local -a run_args=(
    run --rm -it
    --network host
    -u "${docker_uid}:${docker_gid}"
    -e DISPLAY
    -e XAUTHORITY=/tmp/.kanvis_xauthority
    -v /tmp/.X11-unix:/tmp/.X11-unix
    -v "${xauth_tmp}:/tmp/.kanvis_xauthority:ro"
    -e KANVIS_HAND_HOST=127.0.0.1
    -e "KANVIS_HAND_PORT=${PORT}"
    -e MINIO_ENDPOINT
    -e MINIO_ACCESS_KEY
    -e MINIO_SECRET_KEY
    -e "MINIO_SECURE=${MINIO_SECURE:-0}"
    -e KANVIS_MINIO_BUCKET
    -e KANVIS_SESSION_SEARCH_ROOT
  )
  if [[ -n "${KANVIS_POSE_DEBUG:-}" ]]; then
    run_args+=(-e "KANVIS_POSE_DEBUG=${KANVIS_POSE_DEBUG}")
  fi
  if [[ -n "${KANVIS_VIEWER_SESSION:-}" ]]; then
    run_args+=(-e "KANVIS_VIEWER_SESSION=${KANVIS_VIEWER_SESSION}")
  fi
  if [[ "${KANVIS_MOUNT_OD_SRC:-0}" == "1" ]]; then
    echo "    montando $OD → /opt/har_v2/object_detection (ro)"
    run_args+=(-v "${OD}:/opt/har_v2/object_detection:ro")
  fi
  run_args+=("$viewer_image")
  docker "${run_args[@]}"
}

cmd_theft_session() {
  if [[ $# -lt 1 ]]; then
    echo "Uso: $(basename "$0") theft-session <session_id|prefijo> [--chunk chunk_001] [--json-out /tmp/out.json]" >&2
    exit 2
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "ERROR: $CONTAINER no está en marcha — ./deploy.sh up" >&2
    exit 1
  fi
  echo "==> theft-session vía docker exec $CONTAINER (sin Tk)"
  docker exec \
    -e KANVIS_HAND_HOST=127.0.0.1 \
    -e KANVIS_HAND_PORT=50051 \
    -e MINIO_ENDPOINT \
    -e MINIO_ACCESS_KEY \
    -e MINIO_SECRET_KEY \
    -e "MINIO_SECURE=${MINIO_SECURE:-0}" \
    -e KANVIS_MINIO_BUCKET \
    -e KANVIS_SESSION_SEARCH_ROOT \
    "$CONTAINER" \
    python3 /opt/har_v2/object_detection/theft_filter_session_cli.py "$@"
}

cmd_hoi_ping() {
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "ERROR: $CONTAINER no está en marcha — ./deploy.sh up" >&2
    exit 1
  fi
  echo "==> hoi-ping en $CONTAINER (usa env del entrypoint; no pasar -e vacío desde el host)"
  docker exec "$CONTAINER" python3 /opt/har_v2/object_detection/service/hoi_worker_ping.py
}

cmd_pose_diagnose() {
  if [[ $# -lt 1 ]]; then
    echo "Uso: $(basename "$0") pose-diagnose <session_id> [--chunk chunk_001] [--frame N] [--docker]" >&2
    exit 2
  fi
  need_minio_env
  local session="$1"
  shift
  local chunk="chunk_001"
  local frame=32
  local use_docker=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --chunk) chunk="$2"; shift 2 ;;
      --frame) frame="$2"; shift 2 ;;
      --docker) use_docker=1; shift ;;
      *) echo "opción desconocida: $1" >&2; exit 2 ;;
    esac
  done
  export KANVIS_MINIO_BUCKET="${KANVIS_MINIO_BUCKET:-kanvis-chunks}"
  export KANVIS_SESSION_SEARCH_ROOT="${KANVIS_SESSION_SEARCH_ROOT:-sessions/cliente-demo}"
  run_pose_diagnose() {
    python3 "$OD/tools/diagnose_chunk_pose.py" \
      --session "$session" --chunk "$chunk" --frame "$frame"
  }
  if [[ "$use_docker" -eq 1 ]] && docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "==> pose-diagnose vía docker exec $CONTAINER (código = imagen; hace falta restart --build)"
    docker exec \
      -e MINIO_ENDPOINT \
      -e MINIO_ACCESS_KEY \
      -e MINIO_SECRET_KEY \
      -e "MINIO_SECURE=${MINIO_SECURE:-0}" \
      -e KANVIS_MINIO_BUCKET \
      -e KANVIS_SESSION_SEARCH_ROOT \
      "$CONTAINER" \
      python3 /opt/har_v2/object_detection/tools/diagnose_chunk_pose.py \
      --session "$session" --chunk "$chunk" --frame "$frame"
    return
  fi
  echo "==> pose-diagnose en host (git pull aquí; solo minio+cv2; usa --docker si falla)"
  if run_pose_diagnose; then
    return
  fi
  local rc=$?
  if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "==> pose-diagnose en host falló (rc=$rc); reintentando vía docker exec $CONTAINER" >&2
    docker exec \
      -e MINIO_ENDPOINT \
      -e MINIO_ACCESS_KEY \
      -e MINIO_SECRET_KEY \
      -e "MINIO_SECURE=${MINIO_SECURE:-0}" \
      -e KANVIS_MINIO_BUCKET \
      -e KANVIS_SESSION_SEARCH_ROOT \
      "$CONTAINER" \
      python3 /opt/har_v2/object_detection/tools/diagnose_chunk_pose.py \
      --session "$session" --chunk "$chunk" --frame "$frame"
    return
  fi
  return "$rc"
}

cmd_minio_ls() {
  if [[ $# -lt 1 ]]; then
    echo "Uso: $(basename "$0") minio-ls <session_id|prefijo> [--chunk chunk_001]" >&2
    exit 2
  fi
  export KANVIS_MINIO_BUCKET="${KANVIS_MINIO_BUCKET:-kanvis-chunks}"
  export KANVIS_SESSION_SEARCH_ROOT="${KANVIS_SESSION_SEARCH_ROOT:-sessions/cliente-demo}"
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "ERROR: $CONTAINER no está en marcha — ./deploy.sh up" >&2
    exit 1
  fi
  echo "==> minio-ls vía docker exec $CONTAINER"
  docker exec \
    -e MINIO_ENDPOINT \
    -e MINIO_ACCESS_KEY \
    -e MINIO_SECRET_KEY \
    -e "MINIO_SECURE=${MINIO_SECURE:-0}" \
    -e KANVIS_MINIO_BUCKET \
    -e KANVIS_SESSION_SEARCH_ROOT \
    "$CONTAINER" \
    python3 /opt/har_v2/object_detection/service/minio_list_session.py "$@"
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
  verify) cmd_verify ;;
  recover-miniforge) shift; cmd_recover_miniforge "$@" ;;
  recover-mmcv) shift; cmd_recover_mmcv "$@" ;;
  smoke) shift; cmd_smoke "$@" ;;
  minio-ls) shift; cmd_minio_ls "$@" ;;
  pose-diagnose) shift; cmd_pose_diagnose "$@" ;;
  hoi-ping) cmd_hoi_ping ;;
  theft-viewer) cmd_theft_viewer ;;
  theft-viewer-client) shift; cmd_theft_viewer_client "$@" ;;
  theft-session) shift; cmd_theft_session "$@" ;;
  smoke-local) cmd_smoke_local ;;
  smoke-docker) cmd_smoke_docker ;;
  -h|--help|help|"") usage ;;
  *)
    echo "Comando desconocido: $1" >&2
    usage
    exit 2
    ;;
esac