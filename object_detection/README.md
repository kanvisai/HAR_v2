# Hand object detection (zero-shot, experimental)

Offline tool aligned with `docs/HAND_OBJECT_ZERO_SHOT_TEST_PLAN.md`.
Does **not** touch C1/C2/C3, Triton, or production HAR.

## Quick start

```bash
cd object_detection
../har/.venv/bin/pip install PyYAML   # once
../har/.venv/bin/python3 hand_object_viewer_tk.py
```

### Filtro robo (HAR v3 + HOI) sobre sesión MinIO — visor Tk

**Producción (recomendado):** visor en Docker, sin `pip install` en el host:

```bash
cd object_detection/service
cp .env.example .env   # MinIO + bucket
./deploy.sh up --build # servicio gRPC kanvis-harhoi en 127.0.0.1:55551

# Terminal con escritorio (VNC): comprobar DISPLAY
echo $DISPLAY   # p. ej. :1

cd ..
./run_theft_viewer_docker.sh --build   # 1ª vez construye kanvis-theft-viewer
./run_theft_viewer_docker.sh           # GUI; gRPC y MinIO vía .env del service/
```

Mientras editas el visor: `KANVIS_MOUNT_OD_SRC=1` en `.env` y relanza `./run_theft_viewer_docker.sh` (monta `object_detection/` del host).

**Alternativa:** Tk dentro del contenedor GPU (`KANVIS_MOUNT_X11=1` en `.env`, `./deploy.sh restart`, `./run_theft_viewer_docker.sh --in-service`).

Desde portátil con túnel SSH al gRPC (`ssh -L 55551:127.0.0.1:55551 …`) puedes usar la imagen ligera en local con `KANVIS_HAND_PORT=55551` en el entorno del `docker run` (véase `deploy.sh theft-viewer-client`).

Tras **listar** y **ejecutar** chunks, selecciona una fila: el panel **Vídeo** muestra JPEG de MinIO con **pose**, **HOI-DETR** (mano/objeto, mismo run que el filtro vía `lab_overlay`) y banda **HAR v3** cuando hay acercamiento al cuerpo. Atajos: espacio play, ← → fotogramas.

**Host (dev):** `python3 theft_filter_minio_viewer_tk.py` con `pip install grpcio minio pillow`. Ver `docs/C3_ORQUESTADOR_GRPC_HOI.md`.

Default judge is **HOI-DETR** (Hands23 successor, [AhmadDarKhalil/HOI-DETR](https://github.com/AhmadDarKhalil/HOI-DETR)), not Qwen. VLM is off: the 7B model was OOMing the shared RTX 5090.

## HOI-DETR (Hands23)

The detector is HOI-DETR (ViT-L, trained on Hands23): hand / first-object / second-object boxes plus `hand→firstobject` links. We do **not** use the old Detectron2 Hands23 repo; HOI-DETR is the later checkpoint (+20 mAP₅₀ on Hands23 val).

Per frame, per wrist (Kanvis 8-kpt pose):

1. Square crop, side = `max(256, 2.5 × elbow–wrist)`, shifted 20% of the crop along elbow→wrist.
2. Black-pad if it leaves the 1280×720 frame.
3. Bicubic upscale to 768×768 (no super-resolution).
4. If the wrist is missing, reuse the last valid one for up to 6 frames.
5. Keep the detected hand whose center is nearest our wrist (`0.375 × crop side`). Ignore other people.
6. **holding** only if that hand has a `firstobject` interaction + mapped bbox.

HOI-DETR does **not** emit Hands23 contact labels (`portable object`, grasp type). We store `contact_state: firstobject | none` from its own class set.

### Isolated environment (required)

Do **not** install mmcv/mmdet into `har/.venv` (Python 3.13 + production torch). RTX 5090 needs PyTorch CUDA 12.8+ and mmcv built from source (`TORCH_CUDA_ARCH_LIST=12.0`).

```bash
# 1) clone + ~6 GB weights
bash tools/setup_hoi_detr.sh

# 2) create conda env `codetr` as printed by the script, then:
export HOI_DETR_ROOT=$PWD/third_party/HOI-DETR
export HOI_DETR_CHECKPOINT=$HOI_DETR_ROOT/checkpoints/epoch_5.pth
export HOI_DETR_PYTHON=$HOME/miniforge3/envs/codetr/bin/python

# 3) visor still runs in har/.venv; it talks to HOI via a worker process
../har/.venv/bin/python3 hand_object_viewer_tk.py /path/to/clip_or_session

# headless
../har/.venv/bin/python3 tools/run_hoi_detr_session.py /path/to/clip_or_session
```

Empty `repo_root` / `python_bin` / `checkpoint` in `configs/default.yaml` fall back to those env vars, then `third_party/HOI-DETR`.

Free GPU memory first (`nvidia-smi`). Do not load Qwen and HOI-DETR at the same time.

## Optional VLM / OWLv2

```bash
../har/.venv/bin/pip install torch transformers accelerate Pillow qwen-vl-utils
```

Keep `judges.vlm.enabled: false` unless HOI is off. Dual-hand VLM strip remains available as a fallback.

Pose: `poses_full.npy` (Kanvis/Triton) if present; otherwise **YOLO26s-pose** on the mp4 (`pose_infer` in config → `{clip_stem}_poses_full.npy` cache).

## What is implemented

| Stage | Status |
|-------|--------|
| Session / mp4 loader (8-kpt Kanvis `poses_full`) | Yes |
| Wrist crop 768 (Hands23 geometry) | Yes |
| Judge: HOI-DETR isolated worker | Yes (needs `codetr` env + weights) |
| Judge: heuristic (edges) | Optional |
| Judge: OWLv2 / VLM Qwen | Optional, off by default |
| Fusion + simple events | Yes |
| Tk viewer | Yes |
| SAM3 / 60-clip REPORT.md eval suite | Not in this pass |

Outputs: `outputs_handobj/hand_object_summary.json` under the session folder.

## Labeled testset (HOI accuracy)

JSON with `clips[]` (`path`, `actions[]` with `start`/`end` `MM:SS`, `categories`) and optional `categories[]` (see `docs/categories.json`). Only category ids **1, 2, 3, 10, 11, 12** are scored; carrito/contenedor are skipped.

```bash
cd object_detection

# mp4-only: la 1ª vez preflight/experiment descargan yolo26s-pose y crean
# model_weights/yolo26s-pose.{pt,onnx,engine} (ultralytics en har/.venv).
# Manual: ../har/.venv/bin/python3 tools/setup_yolo26_pose.py

# Background + tail -f (carga HOI_DETR_* + YOLO engine automáticamente)
./tools/run_hoi_testset_preflight.sh /path/testset.json /tmp/preflight_report.json
./tools/run_hoi_testset_experiment.sh /path/testset.json /tmp/hoi_eval

DEBUG=1 ./tools/run_hoi_testset_experiment.sh /path/testset.json /tmp/hoi_eval_debug

# Foreground (manual)
export HOI_DETR_ROOT=... HOI_DETR_CHECKPOINT=... HOI_DETR_PYTHON=...
../har/.venv/bin/python3 tools/hoi_testset_eval.py preflight --testset /path/testset.json --out /tmp/preflight.json
../har/.venv/bin/python3 tools/hoi_testset_eval.py run --testset /path/testset.json --out /tmp/hoi_eval --sample-fps 12,6,3 --min-coverage 0.70
```

Writes per fps: `results_fps12.csv`, `results_fps12.json`, `summary_fps12.json`, plus `run.log` and `gpu_samples.jsonl`. Default pass rule: ≥70% of sampled frames in the action window match the label. Runs **sequentially** (one GPU worker; parallel actions are not recommended).

## Config

`configs/default.yaml`

## Plan reference

Full architecture: `docs/HAND_OBJECT_ZERO_SHOT_TEST_PLAN.md`
