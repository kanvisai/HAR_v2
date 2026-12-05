# YOLO26s-pose (auto)

First preflight/experiment run (or `tools/setup_yolo26_pose.py`) downloads and builds:

- `yolo26s-pose.pt`
- `yolo26s-pose.onnx`
- `yolo26s-pose.engine` ← inferencia (export desde `.pt`; ONNX es artefacto intermedio)

Large files are gitignored; keep them on the pilot machine after the one-time setup.