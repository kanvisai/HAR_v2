# HOI-DETR: paralelismo y optimización (Kanvis theft filter)

Estado actual (~7 s wall / ~6 s `hoi_infer_s` en chunk 48 frames, 28 crops, RTX 5090):

- **Un solo proceso worker** con ViT-L en `cuda:0`.
- **`infer_batch` IPC**: varios crops por mensaje; el forward sigue **imagen a imagen** en `hoi_detr_worker.py`.
- **Paralelizar dos forwards en la misma GPU** con el mismo modelo suele **empeorar** el tiempo (contención SM); el camino es **batch tensor**, **menos crops**, **FP16**, **overlap CPU↔GPU**.

---

## Mapa del tiempo

| Bloque | ~s | Dónde |
|--------|-----|--------|
| MinIO + materializar chunk | 0,3–0,4 | `load_session_s` |
| HAR v3 | &lt;0,5 | CPU poses |
| Decode vídeo + crops + pose | ~1–1,5 | dentro de `hoi_analyze_alarm_s` − `hoi_infer_s` |
| HOI GPU | ~5–6 | `hoi_infer_s` (28 × ~190–200 ms) |

El techo lo marca **28 × tiempo_por_forward**. Bajar a ~3 s implica ~100 ms/infer (batch real + FP16 + resolución) o **menos inferencias** (~15).

---

## Palancas (orden recomendado)

### 1. Config sin tocar código (piloto)

| Variable | Efecto |
|----------|--------|
| `HOI_DETR_BATCH_SIZE=24` | Menos IPC; mismo GPU hasta batch tensor |
| `KANVIS_HOI_WARMUP_INFER=2` | 1ª alarma ≈ siguientes |
| `HOI_DETR_FP16=1` | Menor tiempo por forward en Ada/Blackwell; validar calibración holding/empty |
| `HOI_DETR_CROP_PX=640` o `512` | Menos tokens ViT; revisar en chunk difícil |
| `HOI_DETR_IPC_JPEG=1` | Menos I/O `/dev/shm` (defecto ON) |

Meta piloto con FP16 + 640: **~4,5–5 s** `hoi_infer_s` si no hay regresión de score.

### 2. Overlap CPU ↔ GPU (**implementado** en `handobj/pipeline.py`)

Con `HOI_DETR_ASYNC_PIPELINE=1` (defecto) y `HOI_DETR_IN_FLIGHT=2`:

- Prefetch del **siguiente frame** mientras se procesa el actual.
- Hasta **2 batches** HOI en vuelo: mientras la GPU trabaja un batch, el CPU prepara crops del siguiente.

Diseño:

```mermaid
flowchart LR
  A[Thread decode/crops] --> Q[cola crops]
  Q --> B[IPC batch al worker]
  B --> C[GPU forward]
  C --> D[fusion + fases]
```

Mientras la GPU procesa el batch *k*, el CPU prepara el *k+1*. Ahorro estimado: **0,5–1,5 s** (todo el decode que hoy se solapa mal con infer).

### 3. Batch tensor en GPU (**implementado**)

`object_detection/tools/hoi_detr_inference_batch.py` + `HOI_DETR_GPU_BATCH=1` (defecto) en el worker.

Un `infer_batch` IPC hace **un** `extract_feat` + `query_head` para N crops del mismo tamaño (768×768). Si falla (OOM/shape), vuelve a forwards secuenciales.

Implementación original en HOI-DETR (`run_inference_batch(images[])`):

1. Ejecute el **preprocess pipeline** por imagen (mmcv `Compose` suele ser por-item).
2. **Apile** tensores y haga **un** `model.forward` (o API batch de mmdet si el config lo permite).
3. Desempaquete detecciones y relaciones HOI por índice.

Con batch 8–16 en 5090, objetivo orientativo: **~80–120 ms/crop amortizado** → 28 crops en **~2,5–3,5 s** GPU.

Hasta entonces, subir `HOI_DETR_BATCH_SIZE` solo reduce overhead Python/IPC (~0,2–0,4 s).

### 4. Menos crops (producto + rendimiento)

28 inferencias / 48 frames ≈ cada mano visible ~58% frames.

**Piloto theft filter (implementado):**

| Variable | Efecto |
|----------|--------|
| `HOI_DETR_FRAME_STRIDE=2` | HOI solo en frames `0,2,4…`; intermedios se rellenan (`hoi_stride_carried`) |
| `HOI_DETR_MIN_WRIST_CONF` | Más estricto → menos crops (sin muñeca → ya no hay HOI) |
| `HOI_DETR_MIN_ELBOW_CONF` | Idem si falta codo |

Smoke: mirar `timing.hoi.infer_calls`, `frame_stride`, veredicto vs baseline.

Sin stride, otras opciones **solo si la spec lo permite**:

- No re-inferir mano con estado estable `holding` y crop casi idéntico (futuro).

Ahorro lineal stride 2: ~−50% `hoi_infer_s` si la mayoría de frames tenían crop.

### 5. Largo plazo

- **TensorRT / torch.compile** del backbone (depende de ops mmcv custom).
- **Checkpoint más ligero** (ViT-B) si la métrica de testset lo permite.
- **Segunda GPU**: solo si hay **dos alarmas concurrentes**; una alarma → una GPU sigue siendo 1 cola.

---

## Cómo medir cada cambio

Mismo smoke, mirar:

- `timing.hoi_infer_s`, `ms_per_infer_gpu`, `infer_ipc_batches`
- Veredicto y `hands.*.segments` vs baseline `chunk_001`

No comparar solo `wall_s` si cambias warmup o MinIO.

---

## Objetivo “batch 24 ≈ 1 s”

Requiere **batch tensor** (sección 3) + FP16 + posiblemente `crop_px` 512–640. Con el worker actual (24 forwards secuenciales) el límite es ~24 × 150 ms ≈ **3,6 s** solo GPU, sin contar CPU.