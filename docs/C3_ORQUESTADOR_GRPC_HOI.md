# Guía C3 — servicio gRPC `kanvis-harhoi` (HAR v3 + filtro HOI-DETR)

Documento para el **orquestador C3**: cómo llamar al contenedor GPU, qué enviar en cada RPC, qué hacer con las respuestas y cómo ejecutar un **smoke de paridad** (mismo JSON y tiempos que el piloto en `wudalkot`).

**Relacionado:**

| Documento | Contenido |
|-----------|-----------|
| `docs/KANVIS_HAND_GRPC_C3.md` | Referencia técnica del proto y despliegue Docker |
| `docs/THEFT_CANDIDATE_FILTER_C3.md` | Veredictos, sombra, reintentos |
| `object_detection/service/proto/kanvis_hand.proto` | Contrato gRPC |

**Estado piloto (diciembre 2026):** modo **sombra** — C3 **persiste** el JSON del filtro y **no** modifica la alarma hasta decisión de producto.

---

## 1. Qué es y dónde vive

| Concepto | Valor piloto |
|----------|----------------|
| Imagen Docker | `kanvis-harhoi:1.0.0` |
| Contenedor | `kanvis-harhoi` |
| Puerto **dentro** del contenedor | `50051` |
| Puerto **en el host GPU** (ej. `wudalkot`) | `55551` → mapeado a `50051` (`KANVIS_HARHOI_PORT` en `.env`) |
| Transporte | gRPC **sin TLS** (`grpc.insecure_channel`) — usar solo red de confianza (VPN / VLAN) |
| Paquete proto | `kanvis.hand.v1` |
| Servicio | `HandInference` |

El servicio:

1. Recibe **bucket + prefijo de sesión + `chunk_id`** (C3 **no** sube JPEGs por gRPC).
2. Descarga el chunk desde **MinIO** (mismas credenciales que el piloto).
3. Ejecuta **HAR v3** y/o **filtro HOI-DETR** y devuelve **JSON UTF-8** + `exit_code`.

Solo **HOI-DETR** usa GPU en el filtro (OWL-ViT / VLM / heurística desactivados en producción).

---

## 2. Cuándo llama C3 (flujo de alarma)

```mermaid
sequenceDiagram
  participant C3 as C3
  participant MinIO as MinIO
  participant HOI as kanvis-harhoi gRPC

  Note over C3: Modelo de robo dispara en chunk_N
  C3->>MinIO: chunk_N ready (frames + poses)
  C3->>HOI: RunHarV3(bucket, session_prefix, chunk_N)
  HOI->>MinIO: download chunk_N
  HOI-->>C3: JSON HAR v3 + exit_code
  C3->>HOI: RunTheftFilter(..., har_json, next_chunk_status)
  HOI->>MinIO: download chunk_N (+ chunk_N+1 si aplica)
  HOI-->>C3: JSON filtro + exit_code + timing
  Note over C3: Sombra: guardar JSON; no cambiar alarma
```

| RPC | Cuándo | GPU |
|-----|--------|-----|
| `RunHarV3` | Opcional si C3 ya quiere HAR antes del filtro, o para telemetría | No |
| `RunTheftFilter` | **Siempre** tras alarma del modelo de robo en ese `chunk_id` | Sí (HOI-DETR) |

**Una llamada = un job.** No invocar `RunTheftFilter` en cada chunk de la sesión, solo en el chunk de **alarma**.

**Recomendación:** llamar primero `RunHarV3`, pasar el `json` completo en `har_json` de `RunTheftFilter` → evita repetir HAR (~0,3–0,5 s) y alinea con el smoke del servidor.

---

## 3. Cómo identificar la sesión en MinIO

Layout típico:

```text
kanvis-chunks/
  sessions/cliente-demo/
    <tienda_uuid>/
      <camara_uuid>/
        <session_id>/
          chunk_001/frames/*.jpg
          chunk_001/poses_full.npy
          chunk_001/frames_meta.json
          …
```

### Campo `session_prefix`

Dos formas válidas:

1. **Prefijo completo** (recomendado en piloto, sin ambigüedad):

   ```text
   sessions/cliente-demo/b1597c1f-6045-4d61-a147-75e1711aef1f/1d133c9d-18bb-4ac5-88f8-e0a0ba928613/f816bee88ac84ca5ac44701a280c43a2
   ```

2. **Solo `session_id`** (hex): el servicio busca bajo `KANVIS_SESSION_SEARCH_ROOT` (defecto `sessions/cliente-demo`). Puede haber colisiones si hay varias rutas; preferir prefijo completo.

### Campo `chunk_id`

Formato estricto: `chunk_` + dígitos (`chunk_001`, `chunk_003`). Sin `..` en rutas.

### Campo `bucket`

Piloto: `kanvis-chunks` (variable `KANVIS_MINIO_BUCKET` en smoke; el servicio usa el `bucket` del request).

---

## 4. Contrato gRPC

Proto: `object_detection/service/proto/kanvis_hand.proto`

```protobuf
service HandInference {
  rpc RunHarV3(ChunkRequest) returns (JsonReply);
  rpc RunTheftFilter(TheftFilterRequest) returns (JsonReply);
}

message ChunkRequest {
  string bucket = 1;
  string session_prefix = 2;
  string chunk_id = 3;
}

message TheftFilterRequest {
  string bucket = 1;
  string session_prefix = 2;
  string chunk_id = 3;
  string next_chunk_id = 4;       // vacío = el servicio calcula chunk_{N+1}
  string next_chunk_status = 5;   // ver tabla abajo
  string har_json = 6;            // cuerpo JSON de RunHarV3 (campo json del reply)
  bool label_only = 7;            // NO usar en producción
}

message JsonReply {
  int32 exit_code = 1;
  string json = 2;                // UTF-8; exit_code NO va dentro del JSON
}
```

### `next_chunk_status`

| Valor | Uso |
|-------|-----|
| `auto` | Defecto: si existe `chunk_{N+1}` en MinIO, se baja y se miran ~3 s iniciales (veto “objeto vuelve”) |
| `ready` | C3 confirma que el siguiente chunk está listo |
| `not_ready` | Provisional sin chunk siguiente |
| `session_ended` | **No** bajar `chunk_{N+1}`; sesión cerrada. Ideal para **smokes** y último chunk |
| `missing_on_disk` / `invalid` | Tests / errores controlados |

Si `needs_next_chunk: true` en la respuesta, C3 debe **volver a llamar** `RunTheftFilter` cuando `chunk_{N+1}` esté en MinIO (`ready`) o marcar `session_ended`.

### `exit_code` en `JsonReply`

| Código | Significado | C3 |
|--------|-------------|-----|
| `0` | JSON de negocio válido (veredicto calculado) | Persistir; seguir política sombra |
| `10` | Chunk ilegible / sin frames / input inválido | No reintentar en bucle; dejar alarma |
| `20` | Fallo HAR u HOI (worker, timeout) | Reintentar con backoff; revisar logs GPU |

El **RPC gRPC** suele ser `OK` incluso con `exit_code` 10 o 20. Falla el RPC solo con argumentos inválidos (`INVALID_ARGUMENT`) o MinIO caído (`UNAVAILABLE`).

### Errores dentro del JSON

Con `exit_code != 0` puede aparecer `error: { code, message, retryable }` en el cuerpo.

---

## 5. Ejemplo Python (mismo flujo que el smoke del servidor)

C3 puede copiar stubs desde `object_detection/service/kanvis_hand_pb2*.py` o regenerar con `grpc_tools.protoc` desde el `.proto`.

```python
import json
import grpc
from kanvis_hand_pb2 import ChunkRequest, TheftFilterRequest
from kanvis_hand_pb2_grpc import HandInferenceStub

HOST = "wudalkot.ddns.net"  # o IP interna del nodo GPU
PORT = 55551                # KANVIS_HARHOI_PORT en el host (NO es el puerto SSH)
# En el propio servidor GPU: HOST = "127.0.0.1", PORT = 55551
# Túnel local: ssh -L 55551:127.0.0.1:55551 user@host -p <ssh_port>

BUCKET = "kanvis-chunks"
SESSION_PREFIX = (
    "sessions/cliente-demo/b1597c1f-6045-4d61-a147-75e1711aef1f/"
    "1d133c9d-18bb-4ac5-88f8-e0a0ba928613/f816bee88ac84ca5ac44701a280c43a2"
)
CHUNK_ID = "chunk_001"

channel = grpc.insecure_channel(f"{HOST}:{PORT}")
grpc.channel_ready_future(channel).result(timeout=15)
stub = HandInferenceStub(channel)

har_reply = stub.RunHarV3(
    ChunkRequest(bucket=BUCKET, session_prefix=SESSION_PREFIX, chunk_id=CHUNK_ID)
)
assert har_reply.exit_code == 0, har_reply.json
har_body = json.loads(har_reply.json)

flt_reply = stub.RunTheftFilter(
    TheftFilterRequest(
        bucket=BUCKET,
        session_prefix=SESSION_PREFIX,
        chunk_id=CHUNK_ID,
        har_json=har_reply.json,
        next_chunk_status="session_ended",
    )
)
flt_body = json.loads(flt_reply.json)
print("verdict", flt_body.get("verdict"), "wall_s", flt_body.get("timing", {}).get("wall_s"))
```

**Nota red:** desde fuera del servidor, abrir firewall/NAT hacia `55551` (o el puerto configurado). El túnel SSH no expone gRPC salvo `-L 55551:127.0.0.1:55551`.

---

## 6. Qué persistir de la respuesta (sombra)

Campos mínimos recomendados en BD / log de C3:

| Campo | Uso |
|-------|-----|
| `verdict`, `final`, `reason`, `confidence` | Trazabilidad |
| `needs_next_chunk`, `next_chunk.status` | Orquestar segunda pasada |
| `chunk_id`, `schema_version`, `filter_version` | Auditoría |
| `timing` completo | Latencia piloto |
| `har_v3` embebido | Cruce con HAR legacy |
| `hands.left/right` | Debug humano |

Política de supresión de alarmas: `docs/THEFT_CANDIDATE_FILTER_C3.md` §4 (cuando se salga de sombra).

---

## 7. Bloque `timing` (RunTheftFilter)

Tras el arranque del contenedor, el **primer** coste grande es la carga HOI en GPU (`worker_ready_s_at_process_start` en logs, ~10–15 s). **No** es latencia por alarma si `worker_reused: true`.

| Campo | Significado |
|-------|-------------|
| `wall_s` | Tiempo total del RPC (descarga MinIO + pipeline) |
| `wall_s_excluding_hoi_worker_load` | `wall_s` menos carga del worker **en esta petición** |
| `load_session_s` | Materializar chunk desde MinIO |
| `har_v3_s` | HAR dentro del filtro (≈0 si pasaste `har_json`) |
| `hoi_infer_s` | Tiempo GPU+IPC HOI |
| `hoi_infer_calls` | Número de crops inferidos |
| `hoi.worker_reused` | `true` = modelo ya estaba en GPU |
| `hoi.worker_start_error` | `null` si OK; si no, HOI no corrió |
| `hoi.frame_stride` | Ej. `2` → HOI en frames alternos |
| `hoi.min_wrist_conf` | Umbral pose para crop |
| `hoi.infer_ipc_batches` / `hoi.batch_size` | Batches al worker |
| `hoi.gpu_forward_batch_max` | Imágenes por forward CUDA |
| `hoi.ms_per_infer_gpu` | ms/crop amortizado |

Concurrencia: el servicio serializa `RunTheftFilter` con un **lock GPU**; alarmas simultáneas en el mismo host se encolan.

---

## 8. Smoke de paridad (C3 ↔ piloto GPU)

Objetivo: desde C3 (o un portátil) llamar al **mismo** contenedor y comparar JSON/tiempos con el smoke oficial del servidor.

### 8.1 Sesión de referencia (piloto diciembre 2026)

| Parámetro | Valor |
|-----------|--------|
| `bucket` | `kanvis-chunks` |
| `session_prefix` | `sessions/cliente-demo/b1597c1f-6045-4d61-a147-75e1711aef1f/1d133c9d-18bb-4ac5-88f8-e0a0ba928613/f816bee88ac84ca5ac44701a280c43a2` |
| `chunk_id` | `chunk_001` |
| `next_chunk_status` | `session_ended` |

### 8.2 Smoke en el servidor GPU (ground truth)

En el host donde corre el contenedor:

```bash
cd ~/kanvis/piloto_v1/HAR_v2/object_detection/service
./deploy.sh verify
./deploy.sh smoke \
  sessions/cliente-demo/b1597c1f-6045-4d61-a147-75e1711aef1f/1d133c9d-18bb-4ac5-88f8-e0a0ba928613/f816bee88ac84ca5ac44701a280c43a2 \
  chunk_001
```

Equivalente explícito:

```bash
KANVIS_SMOKE_NEXT_CHUNK_STATUS=session_ended ./deploy.sh smoke <session_prefix> chunk_001
```

El script usa `127.0.0.1:50051` **dentro** del contenedor vía `docker exec` (mismo código que C3 llamando al puerto publicado).

### 8.3 Smoke desde C3 (cliente gRPC remoto)

1. Comprobar conectividad: `nc -zv <host_gpu> 55551` (o puerto real).
2. Ejecutar el cliente Python del §5 (mismo `bucket`, `session_prefix`, `chunk_id`, `session_ended`).
3. Guardar JSONs: `har_v3.json`, `theft_filter.json`.

**Script de referencia en repo:** `object_detection/service/smoke_minio.py`  
Desde máquina con repo y `grpcio`:

```bash
cd object_detection
pip install grpcio   # si falta
python3 service/smoke_minio.py \
  "sessions/cliente-demo/b1597c1f-6045-4d61-a147-75e1711aef1f/1d133c9d-18bb-4ac5-88f8-e0a0ba928613/f816bee88ac84ca5ac44701a280c43a2" \
  chunk_001 \
  --host <IP_GPU> \
  --port 55551 \
  --bucket kanvis-chunks \
  --next-chunk-status session_ended \
  --out /tmp/c3_smoke_f816bee8.json
```

C3 **no necesita** MinIO en su máquina para este smoke: solo gRPC hacia el servicio (el contenedor lee MinIO).

### 8.4 Criterios de éxito (paridad)

Con el `.env` piloto actual (`FRAME_STRIDE=2`, `FP16=1`, etc.):

| Comprobación | Esperado (orden de magnitud) |
|--------------|------------------------------|
| `RunHarV3.exit_code` | `0` |
| `RunTheftFilter.exit_code` | `0` |
| `verdict` | `indeterminate` |
| `reason` | `insufficient_evidence` |
| `har_v3.state` | `approach` |
| `hands.right.outcome` | `STILL_HOLDING` |
| `timing.wall_s` | ~**3,5–5,5 s** (tras warmup) |
| `timing.hoi_infer_s` | ~**3–4,5 s** |
| `timing.hoi.infer_calls` | ~**35–45** (no 0, no 74) |
| `timing.hoi.worker_start_error` | ausente / `null` |
| `timing.hoi.frame_stride` | `2` |

Tiempos exactos varían ±15 % (carga GPU, MinIO). Lo **crítico** es:

- `exit_code == 0` y segmentos en `hands.*` **no vacíos**.
- `hoi_infer_calls > 0` y `worker_start_error == null`.

Si `hoi_infer_calls == 0` o `hands.*.segments == []` → revisar `docker logs kanvis-harhoi` (fallo HOI); no dar por bueno el smoke.

### 8.5 Checklist rápido C3

- [ ] `session_prefix` completo (tienda + cámara + sesión)
- [ ] `chunk_id` del chunk de **alarma**
- [ ] `har_json` = respuesta completa de `RunHarV3` (campo `json` del reply)
- [ ] `next_chunk_status=session_ended` en smokes / último chunk conocido
- [ ] Persistir `timing` y `filter_version` en sombra
- [ ] Reintento solo si `exit_code == 20` o `error.retryable == true`

---

## 9. Integración en el job C3 (pseudocódigo)

```text
on_theft_alarm(session, chunk_id):
  bucket = config.KANVIS_MINIO_BUCKET
  prefix = session.minio_prefix   // prefijo completo recomendado

  har = grpc.RunHarV3(bucket, prefix, chunk_id)
  if har.exit_code == 20:
      schedule_retry()
      return
  if har.exit_code == 10:
      log_and_keep_alarm()
      return

  status = "session_ended" if session.closed else "auto"
  flt = grpc.RunTheftFilter(
      bucket, prefix, chunk_id,
      har_json=har.json,
      next_chunk_status=status,
  )
  store_shadow_result(flt.json)

  if flt.exit_code == 20:
      schedule_retry()
  if json.parse(flt.json).needs_next_chunk:
      enqueue_followup_when_next_chunk_ready()
```

---

## 10. Soporte y logs

En el servidor GPU:

```bash
./deploy.sh logs          # seguir arranque / warmup
./deploy.sh status
docker logs kanvis-harhoi 2>&1 | tail -100
```

Líneas útiles: `RunTheftFilter timing wall=…`, `hoi_calls=…`, `worker_start_error=…`, `kanvis-harhoi hoi warmup`.

Tras cambios en `object_detection/` o `.env` HOI:

```bash
./deploy.sh restart --build
```

`docker restart` solo **no** actualiza código embebido en la imagen ni variables nuevas del `.env`.

---

## 11. Resumen una línea

**C3:** cuando el modelo de robo dispare, `RunHarV3` + `RunTheftFilter` con **mismo bucket/prefijo/chunk**, **`har_json` reenviado**, gRPC a **`host:55551`**; en sombra guardar JSON; smoke de paridad con la sesión `f816bee8…` / `chunk_001` y `session_ended`.