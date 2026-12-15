# Pose MinIO / `_fixed` — contrato consumidor (C1) y paridad visor

Referencia operativa acordada con C1 para depurar desalineación esqueleto ↔ JPEG.

## §1.2 `pose_frame_overlay_v1.json` (solo consumidor)

Generado al republicar `chunk_NNN_fixed/` con `fix_session_chunk_pose_coords.py` (script C1 actualizado).

| Campo | Uso |
|-------|-----|
| `meta.json` → `"pose_frame_overlay_v1": "pose_frame_overlay_v1.json"` | Ruta del sidecar |
| Cabecera `order_is_jpeg_slot_not_pose_row: true` | `order` = slot JPEG denso; **no** fila de pose |
| `overlay_consumer_only` / `inference_must_not_read: true` | Visor/diagnose sí; filtro inferencia **no** debe basar veredicto solo en este JSON |
| Por frame: `file`, `order`, `source_index`, `finite_kp_count`, `valid_mask`, **`pose_usable`** | Si `pose_usable: false` → **sin overlay** (igual que `finite_kp < 2` en `poses_full[source_index]`) |

**No** altera `poses_full.npy`. Mismo contrato de coords que `frames_meta` (proyección sigue en §3.1).

Implementación HAR: `handobj/io/pose_frame_overlay.py`, aplicado en `load_session()` y `tools/diagnose_chunk_pose.py`.

Piloto: re-ejecutar fix/republicación en la sesión para materializar el JSON en `_fixed`. Chunks solo export denso (sin fix) pueden no traer overlay hasta iteración C1.

## §3.1 Proyección consumidor (`video_normalized`)

Cuando `meta.json` o `frames_meta.json` declaran **explícitamente**:

```text
pose_coordinate_space: video_normalized
```

(o `pose_coordinate_space_schema: kanvis_pose_chunk_v1`):

1. Usar **solo** `poses_full[source_index]` del manifest (`source_index` ≡ `poses_full_row_index`).
   - `order` = índice del JPEG en la rejilla densa (~6 fps); **no** tiene que coincidir con `source_index` (~12 Hz pose → a menudo `source_index ≈ 2 × order`).
   - JPEG alineado en tiempo vía `rel_ts[source_index]` (`jpeg_pose_time_aligned`); **no** reindexar manifest a `source_index = order`.
   - Si la fila no tiene KP finitos (`finite_kp < 2`): **sin overlay**; no usar `poses_full[order]` como sustituto.
2. Proyectar a píxeles del **JPEG decodificado** (no un 1280×720 fijo de sesión):
   - `px = x_norm * jpeg_width_decode`
   - `py = y_norm * jpeg_height_decode`
3. **No** aplicar corrección legacy `legacy_infer_xy_over_native_wh` encima.
4. **No** deshacer letterbox YOLO en el consumidor (C1 ya hizo remap en republicación).

Implementación: `c1_video_normalized_row_to_kpts()` en `object_detection/handobj/io/pose_coords.py`.

### Escala de inferencia (consumidor, sin reescribir el `.npy`)

En chunks reales las cifras a veces siguen siendo `x_infer / W_nativo` (equivale a la coord. de vídeo partida por ~2 cuando el prep es 640 y el JPEG es 1280). Multiplicar solo por el ancho del JPEG deja el esqueleto a media escala, fuera del cuerpo. `chunk_pose_needs_prep_scale()` lo detecta en el chunk (la mayoría de filas con torso, tras ×`W/W_prep`, sigue dentro de 0–1) y `load_session()` aplica esa escala solo entonces. Si las cifras ya son video 0–1, no se tocan.

Chunks **sin** meta explícita → misma fila `poses_full[source_index]` con `pose_pixel_kpts` (**video** o **letterbox** según export denso). **No** usar `playback`/`merged` en el filtro/visor (evita desfase temporal mano adelantada).

## Prueba de un frame (separar datos C1 vs UI)

```bash
cd object_detection/service
./deploy.sh pose-diagnose SESSION_ID --chunk chunk_001 --frame 32
```

Interpretación:

| Resultado | Conclusión |
|-----------|------------|
| `px` C1 cae sobre el hombro en el bitmap y el overlay en pantalla va corrido | UI (escala canvas / letterbox de widget); el visor Tk escala imagen+overlay juntos tras dibujar — revisar si hay otro transform. |
| `px` cae en vacío (muy a la derecha) con sujeto centro-izquierda y meta `video_normalized` | **Datos C1** incoherentes (meta dice vídeo, `.npy` legacy). |
| `LS_norm` ~ (0.85, 0.90) con persona no en el borde | Marca `C1_DATA_SUSPECT` en debug del visor. |

## Trampa `_fixed`

El pipeline C1 puede etiquetar `video_normalized` en `_fixed` **copiando las mismas cifras** del chunk original si el original ya mentía en meta.

**No** inferir `video_normalized` solo por nombre `chunk_NNN_fixed` sin meta.

Remedio en origen (C1):

```bash
python .../fix_session_chunk_pose_coords.py SESSION --chunk chunk_001 --force
```

## Diagnóstico y visor

- `KANVIS_POSE_DEBUG=1` → línea con `LS_norm`, `proj=c1_video` vs `hybrid_*`, `C1_DATA_SUSPECT`.
- Filtro robo usa el mismo `load_session()`; si los datos están mal, HOI/veredicto también.

## UI (visor Tk)

Dibujar overlays sobre el `bgr` decodificado y **después** escalar el RGB para el `PhotoImage` (escala uniforme). No aplicar “fudge” de offsets en pose.