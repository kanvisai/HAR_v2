#!/usr/bin/env bash
# Experimento HOI testset en background (batería fps + informes CSV/JSON).
#
# Uso:
#   ./tools/run_hoi_testset_experiment.sh /path/testset.json /path/output_dir
#   DEBUG=1 ./tools/run_hoi_testset_experiment.sh ...   # --debug límites por defecto
#
# Variables opcionales:
#   SAMPLE_FPS=12,6,3   MIN_COVERAGE=0.50
#   PASS_METRIC=evaluable|presence|trace|all   MIN_EVALUABLE_FRAMES=3
#   MIN_TRACE_OVERLAP=0.45
#   MIN_PRESENCE_SEC_RATE=0.5   MIN_PRESENCE_SECONDS=1
#   DEBUG=1  DEBUG_MAX_CLIPS=2  DEBUG_MAX_ACTIONS=8
#   HOI_DETR_*  HAR_PYTHON  GPU_POLL_S=2
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=hoi_testset_env.sh
source "$SCRIPT_DIR/hoi_testset_env.sh"

TESTSET="${1:?Usage: $0 /path/testset.json /path/output_dir}"
OUT_DIR="${2:?Usage: $0 /path/testset.json /path/output_dir}"

SAMPLE_FPS="${SAMPLE_FPS:-12,6,3}"
MIN_COVERAGE="${MIN_COVERAGE:-0.50}"
PASS_METRIC="${PASS_METRIC:-evaluable}"
MIN_EVALUABLE_FRAMES="${MIN_EVALUABLE_FRAMES:-3}"
MIN_PRESENCE_SEC_RATE="${MIN_PRESENCE_SEC_RATE:-0.5}"
MIN_PRESENCE_SECONDS="${MIN_PRESENCE_SECONDS:-1}"
MIN_TRACE_OVERLAP="${MIN_TRACE_OVERLAP:-0.45}"
GPU_POLL_S="${GPU_POLL_S:-2}"
DEBUG="${DEBUG:-0}"
DEBUG_MAX_CLIPS="${DEBUG_MAX_CLIPS:-2}"
DEBUG_MAX_ACTIONS="${DEBUG_MAX_ACTIONS:-8}"

if ! TESTSET_ABS="$(cd "$(dirname "$TESTSET")" 2>/dev/null && pwd)/$(basename "$TESTSET")"; then
  TESTSET_ABS="$(readlink -f "$TESTSET" 2>/dev/null || echo "$TESTSET")"
fi
if [[ ! -f "$TESTSET_ABS" ]]; then
  echo "ERROR: testset not found: $TESTSET" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
LOG="$OUT_DIR/run.log"
PIDFILE="$OUT_DIR/experiment.pid"
META="$OUT_DIR/experiment.meta"

hoi_testset_check_env
ensure_yolo_pose_weights

cd "$HOI_TESTSET_ROOT"

CMD=(
  "$HOI_TESTSET_PYTHON" tools/hoi_testset_eval.py run
  --testset "$TESTSET_ABS"
  --out "$OUT_DIR"
  --sample-fps "$SAMPLE_FPS"
  --min-coverage "$MIN_COVERAGE"
  --pass-metric "$PASS_METRIC"
  --min-evaluable-frames "$MIN_EVALUABLE_FRAMES"
  --min-presence-sec-rate "$MIN_PRESENCE_SEC_RATE"
  --min-presence-seconds "$MIN_PRESENCE_SECONDS"
  --min-trace-overlap "$MIN_TRACE_OVERLAP"
  --gpu-poll-s "$GPU_POLL_S"
)

if [[ "$DEBUG" == "1" ]] || [[ "$DEBUG" == "true" ]] || [[ "$DEBUG" == "yes" ]]; then
  CMD+=(--debug --debug-max-clips "$DEBUG_MAX_CLIPS" --debug-max-actions "$DEBUG_MAX_ACTIONS")
fi

# Argumentos extra: ./script testset out -- --sample-fps 6
if [[ "${3:-}" == "--" ]]; then
  shift 3
  CMD+=("$@")
fi

: >"$LOG"
nohup "${CMD[@]}" >/dev/null 2>&1 &
PID=$!
echo "$PID" >"$PIDFILE"
{
  echo "started_at=$(date -Iseconds)"
  echo "pid=$PID"
  echo "log=$LOG"
  echo "out_dir=$OUT_DIR"
  echo "testset=$TESTSET_ABS"
  echo "sample_fps=$SAMPLE_FPS"
  echo "min_coverage=$MIN_COVERAGE"
  echo "pass_metric=$PASS_METRIC"
  echo "min_evaluable_frames=$MIN_EVALUABLE_FRAMES"
  echo "min_presence_sec_rate=$MIN_PRESENCE_SEC_RATE"
  echo "min_presence_seconds=$MIN_PRESENCE_SECONDS"
  echo "min_trace_overlap=$MIN_TRACE_OVERLAP"
  echo "debug=$DEBUG"
  echo "command=${CMD[*]}"
} >"$META"

echo "Experimento lanzado en background (pid $PID)."
echo "  testset:   $TESTSET_ABS"
echo "  salida:    $OUT_DIR"
echo "  log:       $LOG"
echo "  sample_fps: $SAMPLE_FPS  min_coverage: $MIN_COVERAGE"
echo
echo "Seguir el log en tiempo real:"
echo "  tail -f '$LOG'"
echo
echo "GPU (muestreo durante la corrida):"
echo "  tail -f '$OUT_DIR/gpu_samples.jsonl'"
echo
echo "Estado del proceso:"
echo "  kill -0 $PID 2>/dev/null && echo running || echo finished"