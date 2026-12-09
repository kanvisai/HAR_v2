# Integración C3 — filtro de candidato a robo (HOI-DETR + HAR v3)

Documento para el orquestador **C3**. Describe qué hace el filtro, cuándo llamarlo, qué JSON devuelve y qué debe hacer C3 con cada veredicto.

**Código:** `object_detection/theft_filter/`  
**CLI:** `python3 -m theft_filter.cli`  
**Servicio que debe llamar C3:** contenedor gRPC — guía paso a paso y smoke: `docs/C3_ORQUESTADOR_GRPC_HOI.md`; referencia proto: `docs/KANVIS_HAND_GRPC_C3.md`. El CLI de abajo sigue siendo el mismo contrato de JSON, para depurar en el host.  
**Diseño de referencia:** `object_detection/docs/THEFT_CANDIDATE_FILTER_DESIGN_CLAUDE_v2.md`  
**Última alineación con código:** diciembre 2026 (`filter_version` `1.0.0`).

El filtro **no detecta robos**. El modelo de robo sigue siendo quien abre la alarma. Este proceso solo reclasifica esa alarma.

**Modo actual: sombra.** C3 debe guardar el JSON y dejar la alarma como está. No suprimir ni confirmar en producción hasta una revisión con robos reales etiquetados. El filtro HAR v3 que ya corre hoy se mantiene.

---

## 1. Qué decide

Sobre el chunk en el que saltó el modelo de robo, el filtro mira dos cosas:

1. **HAR v3:** si hubo acercamiento de una mano al cuerpo. Sin ese acercamiento no hay ocultación (la persona puede haber dejado el producto en la estantería).
2. **HOI-DETR:** por cada mano, si tuvo un objeto y luego esa mano se ve sin objeto.

Tiempos (iguales a 3 fps y a 6 fps):

| Paso | Duración |
|------|----------|
| Confirmar que tiene objeto | 1,00 s de frames `holding` |
| Confirmar que ya no lo tiene | 0,67 s de frames `empty` |
| El objeto vuelve en el chunk siguiente | solo cuenta si reaparece en los primeros 1,33 s |

Un `empty` con la mano en el bolsillo o pegada al torso **sí cuenta** como suelta. Un `unknown` (muñeca no vista, `pocket_not_evaluated`, borrosa) **no** cuenta como vacía.

Las dos manos se evalúan por separado. Si solo una vuelve a tener objeto, cae esa mano. La otra puede seguir siendo robo tentativo.

---

## 2. Cuándo lo llama C3

Solo cuando el **modelo de robo ya ha disparado** en un chunk. Un job por alarma, no un job por cada chunk de la sesión.

Entrada: la carpeta del chunk, ya en disco (el mismo layout que MinIO):

| Ruta | Obligatorio |
|------|-------------|
| `chunk_00N/frames/*.jpg` | sí |
| `chunk_00N/poses_full.npy` | sí |
| `chunk_00N/frames_meta.json` | muy recomendable (`export_fps`, tiempos) |
| `chunk_00N/meta.json` | recomendable |
| Sesión padre (`playback_poses.json`, `merged.npy`) | recomendable; el loader la usa si está al lado |

La sesión es `chunk_00N.parent`. El filtro no recorre el resto de chunks salvo el inmediatamente siguiente, y de ese solo unos 3 s.

---

## 3. Comando

Desde `object_detection`, con el venv de `har` (el mismo que ya usa HOI y HAR v3):

```bash
cd /ruta/HAR_v2/object_detection
../har/.venv/bin/python3 -m theft_filter.cli /ruta/sesion/chunk_003
```

Con el JSON de HAR v3 que C3 ya haya calculado (evita lanzar HAR otra vez):

```bash
../har/.venv/bin/python3 -m theft_filter.cli /ruta/sesion/chunk_003 \
  --har-json /tmp/har_v3_chunk_003.json
```

Chunk siguiente ya listo:

```bash
../har/.venv/bin/python3 -m theft_filter.cli /ruta/sesion/chunk_003 \
  --next-chunk /ruta/sesion/chunk_004 \
  --next-chunk-status ready
```

Último chunk de la sesión (no existe `chunk_004`):

```bash
../har/.venv/bin/python3 -m theft_filter.cli /ruta/sesion/chunk_003 \
  --next-chunk-status session_ended
```

| Argumento | Uso |
|-----------|-----|
| `chunk_dir` | Carpeta `chunk_00N` de la alarma |
| `--har-json` | JSON que ya devolvió `har_v3_report.py`. Si no se pasa, el filtro llama a HAR v3 él mismo |
| `--next-chunk` | Carpeta `chunk_00{N+1}` |
| `--next-chunk-status` | `auto` (defecto), `ready`, `not_ready`, `session_ended`, `missing_on_disk`, `invalid` |
| `--label-only` | No usar. Ignora los scores de HOI. Solo pruebas |

**stdout** es un único JSON. C3 debe parsear solo stdout. stderr puede llevar trazas de HAR o de HOI y no forma parte del contrato.

**Exit code**

| Código | Significado |
|--------|-------------|
| 0 | Hay veredicto (`false_positive`, `tentative_theft` o `indeterminate`) |
| 10 | El chunk no se puede leer (faltan `frames/` o `poses_full.npy`, manifest inválido) |
| 20 | HOI no pudo correr (pesos, timeout, error de inferencia) |

En 10 y 20 el stdout sigue siendo un JSON con `verdict: "indeterminate"` y un objeto `error`.

---

## 4. Qué debe hacer C3 con el veredicto

Hoy, en sombra: **persistir el JSON en el registro de la alarma y no cambiar la alarma.**

Cuando se active el modo enforce, la regla es:

| Condición | Acción |
|-----------|--------|
| `final: true` y `verdict: "false_positive"` y `confidence > 0.50` | Marcar la alarma como falso positivo |
| `final: true` y `verdict: "tentative_theft"` y `confidence > 0.50` | Mantener la alarma como ocultación tentativa. No dice dónde guardó el objeto |
| `final: false` o `verdict: "indeterminate"` | Dejar la alarma como la dejó el modelo de robo |
| `needs_next_chunk: true` | No decidir todavía. Cuando `chunk_{N+1}` esté ready, volver a lanzar el mismo comando con `--next-chunk` y `--next-chunk-status ready`. Si la sesión cierra sin ese chunk, relanzar con `--next-chunk-status session_ended` |
| exit 10 o 20, o `error.retryable: false` | Dejar la alarma. Reintentar solo si `error.retryable` es true (fallo de HOI) |

`confidence` **no viene** cuando el veredicto es `indeterminate`. No inventar un 0.

`policy_fp_candidate: true` significa que el motivo es de política (`wrists_not_visible` o acercamiento no ligado a la suelta) y en v1 **no** se suprime. Guardarlo para contar cuántas alarmas serían FP si más adelante se sube ese umbral. No actuar sobre ese flag.

---

## 5. JSON de salida

### 5.1 Robo tentativo

```json
{
  "schema_version": "1.0",
  "filter": "theft_candidate_hoi_har_v3",
  "filter_version": "1.0.0",
  "chunk_id": "chunk_003",
  "verdict": "tentative_theft",
  "final": true,
  "confidence": 0.86,
  "reason": "holding_then_visible_empty",
  "needs_next_chunk": false,
  "export_fps": 6.0,
  "event": {
    "hand": "right",
    "release_zone": "at_body",
    "release_time_s": 26.17,
    "empty_confirmed_time_s": 27.0
  },
  "har_v3": {
    "state": "approach",
    "source": "har_v3",
    "body_approach": true,
    "approach_events": [
      {"hand": "left", "start_s": 25.6, "end_s": 26.4}
    ],
    "approach_timing_used": true,
    "wrist_coverage": 1.0
  },
  "hands": {
    "left": {"outcome": "NEVER_HELD", "reason": "never_held", "phases": ["empty"]},
    "right": {
      "outcome": "TRANSITION",
      "reason": "holding_then_visible_empty",
      "phases": ["holding", "empty"],
      "release_zone": "at_body",
      "transition_confidence": 0.86
    }
  },
  "next_chunk": {"status": "examined"},
  "limitations": [
    "hoi_does_not_track_object_identity",
    "confidence_not_calibrated"
  ],
  "alarm_window": {"start_s": 24.0, "end_s": 32.0, "frames": 48},
  "parameters": {
    "hold_confirm_s": 1.0,
    "empty_confirm_s": 0.6667,
    "frame_min_evidence": 0.45,
    "threshold": 0.5,
    "return_veto_scope": "hand"
  }
}
```

`release_zone` es `at_body`, `off_body` o `mixed`. Sirve más adelante para el filtro de dónde se escondió el objeto. C3 no tiene que interpretarlo ahora.

### 5.2 Falso positivo

Misma forma, con:

```json
{
  "verdict": "false_positive",
  "final": true,
  "confidence": 0.9,
  "reason": "never_held",
  "needs_next_chunk": false
}
```

### 5.3 Aún no se puede decidir (falta el chunk siguiente)

```json
{
  "verdict": "tentative_theft",
  "final": false,
  "confidence": 0.86,
  "reason": "holding_then_visible_empty",
  "needs_next_chunk": true,
  "next_chunk": {"status": "pending"}
}
```

o, si ni siquiera hay una suelta confirmada:

```json
{
  "verdict": "indeterminate",
  "final": false,
  "reason": "awaiting_next_chunk",
  "needs_next_chunk": true,
  "next_chunk": {"status": "pending"}
}
```

Con `final: false` C3 no toca la alarma. Solo agenda el reintento.

### 5.4 Error

```json
{
  "verdict": "indeterminate",
  "final": true,
  "reason": "hoi_failed",
  "needs_next_chunk": false,
  "error": {
    "code": "hoi_failed",
    "message": "...",
    "retryable": true
  }
}
```

---

## 6. Campos que C3 debe persistir

| Campo | Tipo | Uso |
|-------|------|-----|
| `filter` | string | Siempre `theft_candidate_hoi_har_v3` |
| `filter_version` | string | Para saber con qué binario se calculó |
| `chunk_id` | string | Chunk de la alarma |
| `verdict` | `false_positive` \| `tentative_theft` \| `indeterminate` | Decisión |
| `final` | bool | Solo actuar en enforce si es true |
| `confidence` | number o ausente | Presente solo si el veredicto no es `indeterminate` |
| `reason` | string | Motivo estable. Ver §7 |
| `needs_next_chunk` | bool | Reintentar cuando exista el chunk siguiente |
| `policy_fp_candidate` | bool, opcional | Contar en sombra. No suprimir |
| `event.hand` | `left` \| `right` | Mano de la suelta, si la hay |
| `event.release_time_s` | number | Tiempo de sesión de la suelta |
| `event.release_zone` | `at_body` \| `off_body` \| `mixed` | Dónde estaba la mano al soltar |
| `har_v3.body_approach` | bool o null | null si HAR no pudo ejecutarse |
| `hands` | object | Detalle por mano, para auditoría |
| `limitations` | array | Siempre incluye que HOI no identifica el mismo objeto |
| `error` | object | Solo en fallos de entrada o de HOI |

---

## 7. Motivos (`reason`)

**Robo tentativo**

| reason | Significado |
|--------|-------------|
| `holding_then_visible_empty` | Tuvo objeto y luego la mano se ve vacía, en el chunk de la alarma |
| `holding_then_visible_empty_next_chunk` | La mano se dejó de ver en el chunk de la alarma y en el siguiente se confirma vacía |

**Falso positivo** (confianza > 0,50)

| reason | Significado |
|--------|-------------|
| `never_held` | En el chunk no hubo objeto en las manos, con la mano bastante visible |
| `still_holding` | Sigue teniendo el objeto |
| `holding_returns_in_chunk` | Lo soltó y volvió a tenerlo dentro del mismo chunk |
| `holding_returns_next_chunk` | Volvió a tenerlo en el primer segundo del chunk siguiente |
| `hand_to_hand_transfer` | Pasó de una mano a la otra |
| `no_body_approach` | No hubo acercamiento al cuerpo |

**Indeterminado** (sin `confidence`; la alarma se queda)

| reason | Significado |
|--------|-------------|
| `awaiting_next_chunk` | Hace falta el chunk siguiente |
| `wrists_not_visible` | Tras tener objeto, la muñeca no vuelve a verse. En v1 no suprime |
| `approach_not_linked_to_transition` | El acercamiento al cuerpo no coincide en el tiempo con la suelta. En v1 no suprime |
| `insufficient_evidence` | Pocas frames evaluables |
| `insufficient_duration` | Chunk de menos de 2 s |
| `har_v3_unavailable` | HAR v3 no se pudo ejecutar |
| `har_v3_low_coverage` | HAR no vio acercamiento, pero las muñecas casi no se vieron |
| `low_confidence` | Hay una pista, pero por debajo de 0,50 |
| `next_chunk_unavailable` | C3 dijo que el siguiente chunk estaba listo y no se pudo leer |
| `hoi_failed` | Fallo de HOI |
| `input_invalid` | Chunk ilegible |

---

## 8. Chunk siguiente

Si C3 no pasa `--next-chunk` ni `--next-chunk-status`, el filtro busca `chunk_{N+1}` como hermano de la carpeta. Si existe, lo usa. Si no existe, y la decisión depende de él, responde `needs_next_chunk: true` y `next_chunk.status: "pending"`. No asume que la sesión haya terminado.

C3 debe pasar `session_ended` cuando sepa que no habrá más chunks. Si no, un último chunk puede quedar pendiente para siempre.

El filtro no deduplica dos alarmas del modelo de robo en chunks solapados. Si las dos llevan `event.release_time_s` a menos de 1 s (o a menos del solape entre chunks), C3 debería contarlas como un solo evento y quedarse con el veredicto `final: true` más temprano.

---

## 9. Qué no hace este filtro

- No localiza el escondite (bolsillo, chaqueta, bolsa, carrito).
- No sustituye al modelo de robo.
- No identifica si el objeto que vuelve a la mano es el mismo.
- No corre dentro de Triton. Es un proceso en el host, igual que `har_v3_report.py`.
- No debe usarse para apagar alarmas hasta salir del modo sombra.
