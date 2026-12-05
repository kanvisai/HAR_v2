#!/usr/bin/env bash
# Preflight en background (validación testset + GPU + ETA).
#
# Uso:
#   ./tools/run_hoi_testset_preflight.sh /path/testset.json
#   ./tools/run_hoi_testset_preflight.sh /path/testset.json /path/preflight_report.json
#
# Variables opcionales: SAMPLE_FPS (default 12,6,3), HOI_DETR_*, HAR_PYTHON
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=hoi_testset_env.sh
source "$SCRIPT_DIR/hoi_testset_env.sh"

TESTSET="${1:?Usage: $0 /path/testset.json [report.json]}"
REPORT_JSON="${2:-}"
SAMPLE_FPS="${SAMPLE_FPS:-12,6,3}"

if ! TESTSET_ABS="$(cd "$(dirname "$TESTSET")" 2>/dev/null && pwd)/$(basename "$TESTSET")"; then
  TESTSET_ABS="$(readlink -f "$TESTSET" 2>/dev/null || echo "$TESTSET")"
fi
if [[ ! -f "$TESTSET_ABS" ]]; then
  echo "ERROR: testset not found: $TESTSET" >&2
  exit 1
fi

if [[ -z "$REPORT_JSON" ]]; then
  REPORT_JSON="$(dirname "$TESTSET_ABS")/preflight_report.json"
fi
mkdir -p "$(dirname "$REPORT_JSON")"
REPORT_JSON="$(cd "$(dirname "$REPORT_JSON")" && pwd)/$(basename "$REPORT_JSON")"

RUN_DIR="${HOI_TESTSET_RUN_DIR:-$(dirname "$REPORT_JSON")}"
mkdir -p "$RUN_DIR"
LOG="$RUN_DIR/preflight.log"
PIDFILE="$RUN_DIR/preflight.pid"
META="$RUN_DIR/preflight.meta"

hoi_testset_check_env

cd "$HOI_TESTSET_ROOT"

CMD=(
  "$HOI_TESTSET_PYTHON" tools/hoi_testset_eval.py preflight
  --testset "$TESTSET_ABS"
  --out "$REPORT_JSON"
  --log "$LOG"
  --sample-fps "$SAMPLE_FPS"
)
if [[ -n "${YOLO_POSE_MODEL:-}" ]]; then
  CMD+=(--yolo-model "$YOLO_POSE_MODEL")
fi
if [[ -n "${YOLO_POSE_ENGINE:-}" ]]; then
  CMD+=(--yolo-engine "$YOLO_POSE_ENGINE")
fi
if [[ "${EXPORT_YOLO_ENGINE:-0}" == "1" ]]; then
  CMD+=(--export-yolo-engine)
fi

: >"$LOG"
nohup "${CMD[@]}" >/dev/null 2>&1 &
PID=$!
echo "$PID" >"$PIDFILE"
{
  echo "started_at=$(date -Iseconds)"
  echo "pid=$PID"
  echo "log=$LOG"
  echo "report=$REPORT_JSON"
  echo "testset=$TESTSET_ABS"
  echo "command=${CMD[*]}"
} >"$META"

echo "Preflight lanzado en background (pid $PID)."
echo "  testset:  $TESTSET_ABS"
echo "  report:   $REPORT_JSON"
echo "  log:      $LOG"
echo
echo "Seguir el log en tiempo real:"
echo "  tail -f '$LOG'"
echo
echo "Estado del proceso:"
echo "  kill -0 $PID 2>/dev/null && echo running || echo finished"