# Handoff: esqueleto pose desalineado en visor piloto Kanvis (HAR_v2)

**Audiencia:** agente que depure el problema (prioridad: separar **datos C1** vs **proyección consumidor** vs **UI** vs **código desplegado distinto del git**).

**Estado (dic 2025):** el usuario reporta fallo **“estrepitoso”** — el esqueleto cian **no cae sobre el cuerpo** (a menudo acumulado en esquina inferior derecha o totalmente corrido). Al **inicio** del piloto la alineación era **“bastante más cerca”** (aunque no perfecta); tras iteraciones de contrato C1 + cambios en `load_session()` la percepción empeoró. El **veredicto de robo** también dejó de coincidir con comportamiento anterior (posible efecto colateral de pose/HAR/HOI desincronizados).

**Sesión de referencia:** `85ce63b7836f436bb670a950ca374013`  
**Chunk:** `chunk_001` materializado desde MinIO como `chunk_001_fixed`  
**Repo:** `HAR_v2/object_detection` (+ `har/`, `har_frames/`)

---

## 1. Síntomas observados (usuario)

| Síntoma | Notas |
|--------|--------|
| Esqueleto desplazado respecto al JPEG | Bbox naranja de persona a veces **más razonable** que el esqueleto (misma fuente `kpts` → si bbox OK y esqueleto mal, revisar orden de dibujo o `kpts` distintos entre bbox y skeleton; si ambos mal, proyección). |
| Esquina inferior derecha | Patrón clásico **letterbox tratado como video_normalized** (`× w/h` sin quitar padding YOLO). |
| Desfase temporal (mano/esqueleto **antes** que persona) | Apareció cuando el consumidor usaba **playback/merged** o filas distintas de `clip_f` vs `source_index`. Cambios recientes intentaron fijar **solo `poses_full[source_index]`**. |
| `pose-diagnose --frame 32` | `frame_016.jpg`, `order=16`, `source_index=32`, **finite_kp=0** en filas 16 y 32 → **sin pose usable** en ese instante (C1: hueco detección, no bug manifest). |
| Visor “igual que antes” tras `git pull` | Muy frecuente: **imagen Docker** (`kanvis-harhoi` / `kanvis-theft-viewer`) sin `restart --build` → código viejo en `/opt/har_v2`. |
| Tras alinear contrato C1 | Usuario percibe **peor** alineación global que al principio → hipótesis fuerte: **antes** un modo legacy (letterbox/playback) **coincidía espacialmente por accidente** en algunos frames; **ahora** proyección C1 estricta expone coords incorrectas en `.npy` o frames sin pose. |

---

## 2. Contrato C1 (acordado por email — no renegociar sin C1)

Fuente: intercambio piloto + `docs/POSE_MINIO_FIXED_CONTRACT_AND_IAMODEL_PARITY.md`.

1. **`order` ≠ `source_index` es normal** en `clip_buffer_dense_export_fixed`: JPEG ~6 fps, pose ~12 Hz → `source_index ≈ 2 × order`.
2. **Regla consumidor:** por cada entrada `frames_meta.json`, usar **`poses_full[source_index]`** ( ≡ `poses_full_row_index`). **No** sustituir por `order` si `source_index` está vacío (desalinea tiempo JPEG ↔ pose).
3. Si **`finite_kp < 2`** (o `pose_usable: false` en sidecar): **no dibujar overlay**.
4. Meta explícita **`pose_coordinate_space: video_normalized`:**  
   `px = x_norm * jpeg_decode_width`, `py = y_norm * jpeg_decode_height` — **sin** inverse letterbox YOLO en consumidor.
5. **`pose_frame_overlay_v1.json`** en `_fixed` (post-fix C1): solo pintado/diagnose; **inferencia no debe leerlo** para sustituir `poses_full.npy`.
6. Trampa conocida: `_fixed` con meta `video_normalized` pero **mismas cifras legacy** en `.npy` → síntoma esquina DR + `C1_DATA_SUSPECT` (remedio C1: `fix_session_chunk_pose_coords.py --force`).

---

## 3. Pipeline actual (de MinIO a píxel en pantalla)

```mermaid
flowchart TD
  MinIO["MinIO chunk_001_fixed"]
  Mat["materialize_chunks()"]
  LS["load_session()"]
  Proj["manifest_pose_row_to_kpts()"]
  FI["FrameItem kpts + pose_debug"]
  GRPC["theft_filter gRPC lab_overlay"]
  Tk["theft_filter_minio_viewer_tk"]
  Draw["draw_lab_replay_frame → draw_skeleton"]

  MinIO --> Mat
  Mat --> LS
  LS --> Proj
  Proj --> FI
  FI --> Tk
  GRPC --> Tk
  Tk --> Draw
```

### 3.1 Carga de pose (crítico)

**Archivo:** `object_detection/handobj/io/session_loader.py` → `load_session()`

- Descubre chunks (`chunk_NNN_fixed` sustituye lógico `chunk_NNN`).
- Lee `poses_full.npy` vía `pocket_filter/io.load_poses_array()` con **`min_conf=0.5`** por defecto (`strip_pose_low_conf=True`) → puede **vaciar** joints en visor si conf baja.
- Por cada entrada manifest: **`choose_manifest_pose_index(..., allow_order_fallback=False)`** por defecto (visor también `False`).
- Proyección: **`manifest_pose_row_to_kpts()`** (`handobj/io/pose_coords.py`).
  - Si meta explícita `video_normalized` → **`c1_video_normalized_row_to_kpts`**.
  - Si no → `hybrid_pose_kpts_with_fallback` (video/letterbox + detección glitch esquina DR).
- `respect_valid_mask`: si `valid_mask.npy` y fila false → `kpts` = NaN.
- Si existe **`pose_frame_overlay_v1.json`** y `pose_usable: false` → `kpts` = NaN (`handobj/io/pose_frame_overlay.py`).

### 3.2 Visor Tk

**Archivo:** `object_detection/theft_filter_minio_viewer_tk.py`

- Vídeo local: `load_session(..., pose_order_fallback_if_si_empty=False)` tras bajar chunk.
- Frame JPEG: `VideoFrameReader.read(path)` — para `.jpg` ignora `pose_index` (OK).
- Dibuja: `draw_lab_replay_frame(bgr, fr, row)` → **`fr.kpts`** de `load_session`, HOI de `lab_overlay` gRPC.
- Escala UI: overlay dibujado sobre `bgr` **antes** de `PIL.resize` + `PhotoImage` (escala uniforme) — **no debería** separar imagen y esqueleto salvo bug previo al resize.

**Env útil:** `KANVIS_POSE_DEBUG=1` → línea amarilla inferior + barra estado con `pose_debug`, `poses_full[i]`, `proj=c1_video`, `pose_kp=N/8`.

### 3.3 Servicio gRPC / filtro

**Archivos:** `object_detection/service/server.py`, `object_detection/theft_filter/run.py`

- Mismo `load_session()` para análisis HOI/HAR.
- `lab_overlay` serializa geometría; pose en overlay es opcional (`include_pose`).

### 3.4 Diagnóstico sin visor

```bash
cd object_detection/service
./deploy.sh pose-diagnose <SESSION_ID> --chunk chunk_001 --frame <N>
```

**Archivo:** `object_detection/tools/diagnose_chunk_pose.py`  
Import MinIO vía `service/store_from_env.py` (**sin** cargar protobuf/gRPC).

---

## 4. Cronología aproximada de cambios consumidor (posibles regresiones)

Estos cambios se hicieron en la misma conversación de piloto; **no hay un único commit** documentado aquí — revisar `git log` en:

- `handobj/io/session_loader.py`
- `handobj/io/pose_coords.py`
- `theft_filter_minio_viewer_tk.py`
- `tools/diagnose_chunk_pose.py`

| Cambio | Intención | Riesgo de “empeoró” |
|--------|-----------|---------------------|
| Dejar de usar **playback/merged** para pintado | Arreglar desfase temporal | Espacialmente peor si playback tenía coords más alineadas al JPEG por error |
| Forzar **`source_index`** siempre | Contrato C1 | Correcto en tiempo; si `.npy` legacy mal escaleado, se ve peor que letterbox accidental |
| Proyección **`video_normalized` estricta** | §3.1 C1 | Peor si meta dice video pero `.npy` es letterbox |
| `pose_space_from_meta_detailed`: **no** inferir video solo por `_fixed` | Evitar trampa meta | Chunks fixed sin meta explícita pasan a letterbox — cambio de comportamiento |
| `hybrid_pose_kpts_with_fallback` (glitch DR) | Auto-corregir meta mentirosa | Puede fallar si glitch no detectado o pose parcial |
| Quitar **fallback `order`** cuando `si` vacío | C1 explícito | Menos esqueletos “falsos” desplazados en tiempo; más frames sin dibujo |
| `min_conf=0.5` en `load_session` default | Filtro producción | Visor pierde joints → bbox/esqueleto vacíos o raros |
| `pose_frame_overlay_v1` → anular kpts | Contrato sidecar | Correcto si C1 marca false; si overlay ausente, sin efecto |
| Despliegue Docker vs host | Host = git; Docker = imagen | Usuario ve código viejo → “nada cambia” o mezcla versiones |

**Hipótesis principal de regresión percibida:** el sistema pasó de un **modo híbrido/legacy “más permisivo”** (playback, letterbox, fallback order, `_fixed`→video implícito) a **modo C1 estricto**, que **muestra la verdad** de datos mal remapeados o huecos NaN — visualmente “peor” aunque más correcto semánticamente.

**Hipótesis secundaria:** en frames **con** `finite_kp > 0`, la proyección sigue siendo **modo incorrecto** (`c1_video` sobre coords letterbox) → esquina DR; comprobar con `pose-diagnose` en frames con pose válida (no solo frame 32).

---

## 5. Evidencia concreta (sesión 85ce63b7…)

Salida `pose-diagnose --frame 32` (host, post-fix store_from_env):

```
chunk_dir: chunk_001  minio_marker: chunk_001_fixed
file: frame_016.jpg  si=32  order=16  clip_f32  seq32
jpeg decode: 1280×720
dense_jpeg: True
pose_coordinate_space: 'video_normalized'  meta_explicit=True
frames_source: 'clip_buffer_dense_export_fixed'
poses_full[32] finite_kp=0
poses_full[16] finite_kp=0
```

**Conclusión C1 aceptada:** ese frame **no debe** llevar esqueleto. Si el usuario **sí ve** esqueleto desplazado ahí, el origen **no** es manifest 32≠16 sino:

- otro frame con pose válida pero coords malas, o
- código visor antiguo / otra capa (¿HOI `hand_box` confundido con pose?), o
- `lab_overlay.kpts` distinto de `fr.kpts` (replay path `row.get("kpts")`).

---

## 6. Checklist para el próximo agente (orden recomendado)

### A. Versiones desplegadas

1. En máquina piloto (`wudebian`): ¿visor por `theft-viewer-client`, `theft-viewer` en `kanvis-harhoi`, o python host?
2. Si Docker: `docker exec kanvis-harhoi head -5 /opt/har_v2/object_detection/handobj/io/session_loader.py` (o hash git) vs `git rev-parse HEAD` en host.
3. `KANVIS_MOUNT_OD_SRC=1` monta `object_detection` del host → confirmar si está activo.

### B. Separar datos vs proyección (frames CON pose)

1. Barrer `--frame` en manifest hasta encontrar `finite_kp >= 4` en `pose-diagnose`.
2. En ese frame anotar:
   - `C1 px test` (hombro),
   - `si solo video` vs `si solo letterbox`,
   - `glitch=true/false`,
   - `manifest poses_full[si] → proyección [c1_video|manifest_letterbox|...]`.
3. Si C1 px cae sobre hombro en bitmap pero Tk no → **UI** (`_draw_video_frame`, doble fuente kpts).
4. Si C1 px cae en esquina DR con persona centrada y meta video → **datos C1** (`--force` fix o ticket reinfer).

### C. Visor en tiempo de ejecución

1. `KANVIS_POSE_DEBUG=1`, cargar vídeo, anotar barra: `proj=...`, `row=...`, `pose_kp=...`, `LS_norm=...`, `C1_DATA_SUSPECT`.
2. Comparar **mismo frame**: `fr.kpts[0]` manual vs línea debug vs captura pantalla.
3. ¿`lab_overlay` activo? Modo “HOI+HAR” usa mismos `fr.kpts` para skeleton; HOI cajas vienen de gRPC.

### D. Filtro / confianza

1. Probar `load_session(..., strip_pose_low_conf=False)` en visor (cambio temporal) por si `min_conf=0.5` destruye alineación/bbox.
2. Revisar `valid_mask.npy` en chunk original vs `_fixed`.

### E. Código sospechoso legacy aún presente

- `select_pose_row_and_video_space()` en `pose_coords.py` líneas ~270–271: **`video_norm = pose_space == SPACE_VIDEO or fixed`** — ¿sigue usándose en algún camino fuera de `manifest_pose_row_to_kpts`? (tests sí; producción debería no.)
- Función **`select_pose_row_and_video_space`** vs **`manifest_pose_row_to_kpts`**: garantizar que **todo** pintado pasa por una sola API.

---

## 7. Archivos clave (lectura prioritaria)

| Archivo | Rol |
|---------|-----|
| `object_detection/handobj/io/session_loader.py` | Única fuente `FrameItem.kpts` para visor vídeo local |
| `object_detection/handobj/io/pose_coords.py` | Proyección C1 vs letterbox; glitch; índice manifest |
| `object_detection/handobj/io/pose_frame_overlay.py` | Sidecar `pose_usable` |
| `object_detection/theft_filter_minio_viewer_tk.py` | UI, `load_session`, dibujo |
| `object_detection/handobj/viz/lab_replay.py` | `draw_lab_replay_frame`, fallback `row['kpts']` |
| `object_detection/handobj/viz/overlay.py` | `draw_skeleton` (coords ya en px) |
| `har_frames/pose_pixels.py` | `norm_to_pixel` letterbox/video |
| `object_detection/tools/diagnose_chunk_pose.py` | Ground truth offline |
| `docs/POSE_MINIO_FIXED_CONTRACT_AND_IAMODEL_PARITY.md` | Contrato |
| `object_detection/service/deploy.sh` | `pose-diagnose`, viewer docker |
| `object_detection/pocket_filter/io.py` | `load_poses_array(min_conf=...)` |

---

## 8. Hipótesis rankeadas (para acotar rápido)

1. **H1 – Imagen Docker desactualizada**  
   Síntoma: cambios git no reflejados. Fix: `restart --build` o viewer-client `--build` o `KANVIS_MOUNT_OD_SRC=1`.

2. **H2 – Meta `video_normalized` + `.npy` letterbox (C1_DATA_SUSPECT)**  
   Síntoma: esqueleto esquina DR, `finite_kp>0`. Fix datos C1 `--force`; consumidor: ¿rehabilitar letterbox solo cuando glitch detectado? (ya parcial en `hybrid_pose_kpts_with_fallback`, **no** en rama `c1_video` explícita).

3. **H3 – Regresión por abandono playback**  
   Síntoma: temporal mal, espacial “mejor antes”. Verificar si usuario compara frames donde antes se usaba overlay distinto.

4. **H4 – `min_conf=0.5` en visor**  
   Síntoma: pocos joints, bbox raro. Probar `strip_pose_low_conf=False` solo en visor.

5. **H5 – Doble fuente de kpts en replay**  
   `lab_replay.overlay_row_to_analyzed_frame` puede inyectar `row['kpts']` desde gRPC si `fr.kpts` None — desalinear índices gRPC vs `load_session` local.

6. **H6 – Frames sin pose**  
   Usuario interpreta “falla estrepitosa” mezclando frames vacíos con frames mal proyectados — barrer diagnose con `finite_kp>0`.

7. **H7 – Incóherencia materialización MinIO**  
   `chunk_001` local sin `.kanvis_minio_chunk_source` o caché vieja vs `chunk_001_fixed` en bucket.

---

## 9. Comandos útiles (piloto)

```bash
# Diagnóstico (host, código git)
cd ~/kanvis/piloto_v1/HAR_v2/object_detection/service
./deploy.sh pose-diagnose 85ce63b7836f436bb670a950ca374013 --chunk chunk_001 --frame 32

# Visor con debug
export KANVIS_POSE_DEBUG=1
./deploy.sh theft-viewer-client --build   # o theft-viewer tras restart --build

# Tests locales consumidor
cd object_detection
python3 -m pytest tests/test_pose_coords_c1.py tests/test_pose_frame_overlay.py -q
```

---

## 10. Qué **no** hacer (sin acuerdo C1)

- Reindexar manifest (`source_index = order`).
- Usar `poses_full[order]` como sustituto de `source_index` vacío en producción.
- Aplicar offset manual en el visor Tk “para que cuadre”.
- Inferir `video_normalized` solo por sufijo `_fixed`.

---

## 11. Criterio de éxito

En un frame con **`pose_usable: true`** (o `finite_kp ≥ 4`) y persona visible en JPEG 1280×720:

1. `pose-diagnose` muestra hombro C1 px sobre anatomía en el bitmap guardado.
2. Visor Tk con mismo código muestra esqueleto cian sobre los mismos px (±1–2 px por resize bilinear).
3. Barra debug: `proj=c1_video`, sin `C1_DATA_SUSPECT`, `pose_kp` coherente.
4. HOI/HAR: misma línea temporal (`ts_s`, `source_index`) — desfase mano solo si HOI usa otro reloj (investigar `lab_overlay` aparte).

---

## 12. Contexto filtro robo (colateral)

- `theft_filter/run.py` usa el mismo `load_session()`; `THEFT_FILTER_POSE_ORDER_FALLBACK=1` desaconsejado por C1.
- Si pose mal → geometría muñeca/bolsillo/HAR → veredicto deja de marcar robo aunque antes marcara (con retraso).

---

## 13. Referencias conversación / transcript

Transcript Cursor (historial largo depuración piloto):  
`~/.cursor/projects/home-debian-dev-Proyectos-HAR-v2/agent-transcripts/81a6c1e8-d79a-40b1-9fcb-3a221968c422.jsonl`

Buscar: `pose-diagnose`, `chunk_001_fixed`, `order_fallback`, `video_normalized`, `deploy.sh restart`.

---

*Documento generado para handoff entre agentes. Actualizar sección 5 con nuevos logs `pose-diagnose` en frames con `finite_kp>0` cuando estén disponibles.*