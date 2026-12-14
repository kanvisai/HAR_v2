# Integración C3 — HAR v3 (hand-to-body)

Documento para el orquestador **C3**: contrato de entrada, salida JSON, solape entre chunks e integración operativa.

**Repositorio:** `HAR_v2/har/`  
**Módulo:** mano al cuerpo (sin extensión de brazo).  
**Última alineación con código:** diciembre 2026 (`BODY_CONFIRM_DWELL_S = 1.0`, JSON en inglés).

---

## 1. Resumen ejecutivo

**HAR v3** analiza cada **chunk Kanvis** (`chunk_00N/`) usando:

- `poses_full.npy` del chunk (marcha / índice sparse),
- JPEGs en `frames/` (manifest en `frames_meta.json`),
- datos de **sesión** en el directorio padre (`playback_poses.json`, `merged.npy` recomendados).

Devuelve un JSON compacto por chunk con clave **`har_v3`**: `"none"` o una lista de gestos confirmados **≥ 1,0 s** (mano cerca del torso / zona aproximada de bolsillo).

C3 debe invocar **un job por chunk** cuando el chunk esté *ready*. La deduplicación en **zonas de solape** entre chunks es responsabilidad de C3 (ver §6).

---

## 2. Invocación

### 2.1 Entrada que debe pasar C3

| Parámetro | Valor |
|-----------|--------|
| Ruta principal | `…/<session_uuid>/chunk_00N/` |
| Resolución de sesión | Automática: `session_dir = chunk_00N.parent` |

### 2.2 CLI (producción)

```bash
cd /ruta/HAR_v2/har
.venv/bin/python3 har_v3_report.py /ruta/sesion/chunk_001 -o /tmp/har_v3_chunk_001.json
```

| Stream | Contenido |
|--------|-----------|
| **stdout** | JSON del chunk (§4) |
| **stderr** | Informe de sincronización pose/JPEG (`hybrid_sync_log`) — útil para soporte |

### 2.2.1 Afinar falsos «mano al cuerpo» al caminar

HAR combina **ROI torso** (muñeca dentro de un rectángulo ampliado), **eje brazo–torso** (`axis_tuck`) y **marcha** (`gait` / `gait_peak`). Con el brazo colgando al andar la muñeca puede entrar en el ROI sin ser un acercamiento real.

Variables en el contenedor gRPC (piloto):

| Variable | Efecto típico |
|----------|----------------|
| `HAR_V3_TORSO_ROI_MARGIN=0.06` | Rect torso más ceñido (menos FP brazo al lado). |
| `HAR_V3_GAIT_ROI_VETO=0.18` | Con marcha ligera, no cuenta `roi+eje` salvo tuck profundo. |
| `HAR_V3_GAIT_HARD_VETO=0.40` | Más frames vetados como «marcha clara». |
| `HAR_V3_AXIS_TUCK=0.22` | Exige brazo más pegado para positivo. |
| `HAR_V3_USE_BODY_GEOM=1` | Sustituye ROI+eje por **distancia muñeca–landmarks** (misma regla que el theft-viewer). |

Distancia **geométrica** (módulo `handobj.geometry.body_contact`): mínima distancia de la muñeca a los segmentos hombro–cadera / hombro–codo, normalizada por tamaño del torso; contacto si `≤ ~0,26` o bolsillo. No usa HOI-DETR.

Lab local: `har/.venv/bin/python3 hybrid_arm_probe.py clip.mp4 --gait-hard 0.4 -o trace.csv` y revisar columnas `l_body`, `l_reason`.

### 2.3 API Python (embebida)

```python
from pathlib import Path
from har_v3_export import har_v3_chunk_report

result = har_v3_chunk_report(Path("/ruta/sesion/chunk_001"))
```

Requisitos: `PYTHONPATH` o proceso ejecutado desde el venv de `har/` con dependencias instaladas (`opencv-python`, `numpy`, etc.).

### 2.4 Otros comandos de diagnóstico (no obligatorios en prod)

```bash
.venv/bin/python3 hybrid_sync_log.py /ruta/sesion/
.venv/bin/python3 hybrid_arm_viewer_tk.py /ruta/sesion/   # solo depuración humana
```

---

## 3. Layout de ficheros

### 3.1 Dentro de `chunk_00N/` (obligatorio)

| Fichero / carpeta | Uso |
|-------------------|-----|
| `poses_full.npy` | Serie de pose del chunk; filas alineadas a `source_index` del manifest |
| `frames/*.jpg` | Imágenes exportadas para el chunk |
| `frames_meta.json` | Lista `frames[]` (`file`, `source_index`, `clip_time_seconds`, visibilidad muñeca, etc.) |
| `meta.json` | `dense_slice_index_min`, `frames_uploaded_from_clip_dense`, `temporal_meta.first_sequence_id`, etc. |

### 3.2 En `session_uuid/` (padre del chunk) — altamente recomendado

| Fichero | Uso |
|---------|-----|
| `playback_poses.json` | Pose del track por índice de frame de vídeo (overlay preferido en JPEG dense) |
| `merged.npy` | Fallback por frame de vídeo si playback no tiene joints válidos |
| `clip_buffer.mp4` | Opcional; aspect ratio del vídeo |

Sin `playback` / `merged` en sesión, la geometría en píxeles (ROI, zonas) es menos fiable; persisten señales de eje y marcha en pose.

### 3.3 Qué hace el motor (referencia breve)

Por cada JPEG del manifest del chunk:

1. Alinea pose con el frame de vídeo (`playback` o `merged` en coords **video** si export denso).
2. Usa `poses_full[source_index]` para marcha (`gait`) y contexto sparse del chunk.
3. Aplica reglas *hand-to-body* + confirmación temporal ≥ 1,0 s.
4. Emite eventos en `har_v3`.

La imagen **no** clasifica bolsillo con CNN; solo aporta tamaño de frame y, en casos límite, movimiento del recorte de torso (`absdiff`).

---

## 4. Esquema JSON de salida

### 4.1 Sin detección

```json
{
  "chunk_id": "chunk_001",
  "har_v3": "none"
}
```

### 4.2 Con detección

```json
{
  "chunk_id": "chunk_001",
  "har_v3": [
    {
      "hand": "right",
      "where": "left_pocket",
      "duration_s": 2.33,
      "from_s": 4.0,
      "to_s": 6.33
    }
  ]
}
```

### 4.3 Campos

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `chunk_id` | `string` | Identificador del directorio, p. ej. `chunk_002` |
| `har_v3` | `"none"` \| `array` | Sin eventos confirmados, o lista de gestos |
| `har_v3[].hand` | `"left"` \| `"right"` | Mano (muñeca del track) |
| `har_v3[].where` | `string` | Ver tabla de zonas (§4.4) |
| `har_v3[].duration_s` | `number` | Duración del tramo confirmado (≥ 1,0 s) |
| `har_v3[].from_s` | `number` | Inicio del tramo (ver §5) |
| `har_v3[].to_s` | `number` | Fin del tramo (ver §5) |

**Idioma de strings en eventos:** inglés.

### 4.4 Valores de `where`

| Valor | Significado (aproximado, geométrico) |
|-------|--------------------------------------|
| `left_pocket` | Muñeca en zona baja-izquierda del torso |
| `right_pocket` | Muñeca en zona baja-derecha del torso |
| `chest` | Pecho |
| `abdomen` | Vientre / cadera |
| `torso` | Torso (sin desglose fino) |
| `leg` | Por debajo del torso |
| `unknown` | Zona no clasificada |

> **Nota producto:** `where` no afirma “dentro del bolsillo del pantalón”; es etiqueta geométrica a partir del pose.

### 4.5 Sesión completa (solo si se invoca sobre carpeta sesión, no el caso típico C3)

```json
{
  "session": "<session_uuid>",
  "chunks": [
    { "chunk_id": "chunk_001", "har_v3": "none" },
    { "chunk_id": "chunk_002", "har_v3": [ … ] }
  ]
}
```

C3 debe usar **una llamada por `chunk_00N/`** y el objeto de §4.1 / §4.2.

---

## 5. Semántica de tiempos (`from_s` / `to_s`)

- Referencia interna del motor: **timeline concatenada de la sesión** (todos los JPEGs de `chunk_001`, luego `chunk_002`, …) con **`export_fps`** del manifest (típicamente **3 Hz**).
- **No** es automáticamente el segundo 0 del clip global de tienda si C3 solo expone subclips.

**Recomendación C3:** al persistir o fusionar resultados, mapear a tiempo de clip con:

- `clip_time_seconds` de cada frame en `frames_meta.json`, y/o
- `dense_slice_index_min` + índice de frame de vídeo en `meta.json` del chunk.

Así la deduplicación en solape y la UI usan un eje temporal único.

---

## 6. Solape entre chunks

HAR v3 **no deduplica** solapes:

- Cada job analiza **solo los JPEGs y el `poses_full.npy` de su chunk**.
- Un mismo gesto físico en la ventana de solape puede aparecer en **`chunk_K` y `chunk_K+1`** si ambos chunks incluyen JPEGs de esa ventana.

**Política sugerida para C3:**

1. Ejecutar HAR v3 **por chunk** al cerrar el chunk (paralelizable).
2. Al **merge de sesión**, deduplicar eventos con intersección temporal significativa (misma `hand` + `where`, solape de `from_s`/`to_s` > umbral, p. ej. 0,5 s).
3. Criterio de ganador: mayor `duration_s`, mejor calidad de chunk, o el chunk “dueño” del instante según política de Kanvis.
4. Preferible deduplicar **después** de convertir `from_s`/`to_s` a **segundos de clip** (§5).

No es necesario pasar metadatos de solape al motor HAR; basta la ruta del chunk y la sesión padre accesible.

---

## 7. Integración en el modelo de datos C3

### 7.1 Checklist del job

1. **Trigger:** chunk `ready` → `har_v3_hand_to_body`.
2. **Working directory / venv:** `HAR_v2/har`.
3. **Comando:** `har_v3_report.py <chunk_dir>`.
4. **Persistir:** JSON stdout en el registro del chunk.
5. **Logs:** stderr (sync report); opcional flag `har_v3_low_geometry_confidence` si el informe indica bajo `% overlay video-index OK`.
6. **Errores:** `FileNotFoundError` (falta `poses_full`, `frames`, etc.) → failed/skipped según política C3.

### 7.2 Campos nuevos sugeridos en el documento de chunk

Ejemplo anidado:

```json
{
  "chunk_id": "chunk_002",
  "analytics": {
    "har_v3_hand_to_body": {
      "version": "1.0.0",
      "computed_at": "2026-12-01T12:00:00Z",
      "dwell_confirm_s": 1.0,
      "har_v3": "none"
    }
  }
}
```

Ejemplo aplanado (mínimo):

```json
{
  "chunk_id": "chunk_002",
  "har_v3": "none"
}
```

Campos críticos para reglas y UI:

- `har_v3` (string `"none"` o array)
- `chunk_id` coherente con el job

Metadatos opcionales recomendados:

- `har_module`: `"har_v3_hand_to_body"`
- `har_v3_dwell_s`: `1.0`
- `session_id`

### 7.3 Reglas downstream

- Actuar sobre chunks con `har_v3 !== "none"`.
- Tratar `where` como **indicador aproximado**, no como verdad forense de bolsillo.
- Ignorar tramos &lt; 1,0 s: el motor ya no los exporta.

---

## 8. Diferencias respecto a pipelines anteriores

| Aspecto | HAR v3 (actual) | Notas |
|---------|-----------------|--------|
| Gestos | Mano al cuerpo / bolsillo geométrico | No es `arm_extend` / FSM de extensión |
| Clave JSON | `har_v3` | No reutilizar claves HAR v1/v2 pocket batch |
| Confirmación mínima | 1,0 s | Reduce FPs al caminar |
| Idioma eventos | Inglés | `hand`, `where`, etc. |
| Entrada C3 | Carpeta `chunk_00N/` | Sesión padre para playback/merged |
| Imagen | ROI + motion opcional | No hay modelo visual de bolsillo |

---

## 9. Referencia de código

| Archivo | Rol |
|---------|-----|
| `har/har_v3_export.py` | API `har_v3_chunk_report`, serialización JSON |
| `har/har_v3_report.py` | CLI |
| `har/hybrid_chunk_loader.py` | Carga chunk + sesión, timeline JPEGs |
| `har/hybrid_arm_signals.py` | Reglas hand-to-body, `BODY_CONFIRM_DWELL_S` |
| `har/hybrid_sync_log.py` | Informe sync stderr |

---

## 10. Ejemplo de flujo C3

```text
[Chunk ready chunk_003]
    → spawn: har/.venv/bin/python3 har_v3_report.py $SESSION/chunk_003
    → parse stdout JSON
    → store analytics.har_v3_hand_to_body
    → on session complete: merge chunks, dedupe overlap (§6), expose to rules engine
```

---

## 11. Contacto / evolución

Mejoras previstas (opcional, no bloquean integración):

- Flag CLI `--quiet` (sin sync report en stderr).
- Campos `schema_version` y `timeline_ref` en el JSON de salida.

Para incidencias de alineación pose/JPEG, adjuntar stderr del job y, si es posible, salida de `hybrid_sync_log.py` sobre la misma sesión.