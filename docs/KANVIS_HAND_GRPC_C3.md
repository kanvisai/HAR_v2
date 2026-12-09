# Integración C3 — servicio gRPC HAR v3 + filtro HOI

Documento para el orquestador **C3**. El contenedor sustituye las llamadas por proceso al CLI. El JSON de cada método es el mismo que ya devuelven `har_v3_report.py` y `theft_filter.cli`.

**Guía operativa para C3 (flujo, smoke de paridad, ejemplo tienda/cámara/sesión):** [`docs/C3_ORQUESTADOR_GRPC_HOI.md`](C3_ORQUESTADOR_GRPC_HOI.md).

**Imagen:** `kanvis-harhoi:1.0.0`  
**Contenedor:** `kanvis-harhoi`  
**Proto:** `object_detection/service/proto/kanvis_hand.proto`  
**Puerto:** `50051`  
**Paquete:** `kanvis.hand.v1` / servicio `HandInference`

El filtro **sigue en modo sombra**. C3 guarda el JSON y no cambia la alarma. El detalle de veredictos está en `docs/THEFT_CANDIDATE_FILTER_C3.md`.

---

## 1. Qué hace el contenedor

Un proceso en el host, con GPU y con credenciales de MinIO. No va dentro de Triton.

C3 no descarga el chunk. Le dice al servicio el bucket, el prefijo de la sesión y el `chunk_id`. El servicio baja de MinIO lo que necesita, corre el pipeline y devuelve un JSON.

Dos métodos:

| RPC | Cuándo | Qué corre |
|-----|--------|-----------|
| `RunHarV3` | El chunk está ready y C3 quiere el acercamiento al cuerpo | HAR v3. No usa GPU |
| `RunTheftFilter` | El modelo de robo ya ha disparado en ese chunk | HOI-DETR + HAR v3. Usa la GPU |

Un job por llamada. `RunTheftFilter` solo en la alarma, no en cada chunk de la sesión.

---

## 2. Cómo se arranca

Build desde la raíz del repo `HAR_v2`:

```bash
docker build -f object_detection/service/Dockerfile -t kanvis-harhoi:1.0.0 .
```

En el **primer arranque**, el entrypoint (con `--gpus all` y volumen `kanvis-harhoi-data`) clona HOI-DETR, descarga el checkpoint (~5,5 GiB) e instala Miniforge + `codetr` (PyTorch cu128, mmcv para GPU sm_120). No hace falta montar código ni conda del host.

Arranque en el servidor GPU:

```bash
cd object_detection/service
cp .env.example .env   # solo MinIO + puerto
./deploy.sh up --build
./deploy.sh logs       # 1ª vez: clone + wget + compilación mmcv (tarda)
./deploy.sh smoke <session_id> chunk_003
```

`MINIO_ENDPOINT` es `host:puerto`, sin `http://`. El servicio gRPC lanza el worker HOI con el Python de `codetr` dentro del volumen persistente.

`./deploy.sh smoke-local` corre los tests sin MinIO. `./deploy.sh down` para el contenedor.

También existe `docker-compose.yml` con las mismas variables.

---

## 3. Claves en MinIO

El **prefijo de sesión** es la carpeta que contiene los chunks. En piloto suele ser:

```text
sessions/<tenant>/<supermercado>/<cámara>/<session_id>/chunk_003/frames/*.jpg
sessions/<tenant>/<supermercado>/<cámara>/<session_id>/chunk_003/poses_full.npy
…
```

C3 puede mandar en `session_prefix` **solo el id de sesión** (hex, con o sin guiones). El servicio lo busca bajo `KANVIS_SESSION_SEARCH_ROOT` (por defecto `sessions/cliente-demo`). También vale el prefijo completo si ya lo tenéis.

Ejemplo: `bucket=kanvis-chunks`, `session_prefix=f816bee88ac84ca5ac44701a280c43a2`, `chunk_id=chunk_001`.

`chunk_id` tiene que ser `chunk_` más dígitos (`chunk_003`). El prefijo no puede contener `..`.

Si `RunTheftFilter` va en `auto` y existe `chunk_004/poses_full.npy`, el servicio baja también ese chunk y mira solo los primeros ~3 s. Si C3 sabe que la sesión ha cerrado, manda `next_chunk_status=session_ended`.

---

## 4. RPC

```protobuf
service HandInference {
  rpc RunHarV3(ChunkRequest) returns (JsonReply);
  rpc RunTheftFilter(TheftFilterRequest) returns (JsonReply);
}
```

`ChunkRequest`: `bucket`, `session_prefix`, `chunk_id`.

`TheftFilterRequest`: los mismos tres, más:

| Campo | Uso |
|-------|-----|
| `next_chunk_id` | Vacío: el servicio calcula `chunk_{N+1}` |
| `next_chunk_status` | `auto` (defecto), `ready`, `not_ready`, `session_ended`, `missing_on_disk`, `invalid` |
| `har_json` | JSON que ya devolvió `RunHarV3` para ese chunk. Si viene vacío, el filtro lanza HAR v3 él mismo |
| `label_only` | No usar. Ignora los scores de HOI |

`JsonReply`:

| Campo | Uso |
|-------|-----|
| `exit_code` | `0` veredicto, `10` chunk ilegible (no reintentar), `20` fallo de HOI o de HAR (reintentar) |
| `json` | Documento UTF-8. No incluye `exit_code` |

El RPC responde OK cuando hay JSON, también en 10 y 20. El RPC falla solo si el request es inválido (`INVALID_ARGUMENT`) o MinIO no responde (`UNAVAILABLE`).

---

## 5. Qué hace C3 con la respuesta

Hoy, sombra: persistir `json` en la alarma y no cambiarla.

`RunHarV3` devuelve el JSON de siempre (`har_v3: "none"` o la lista de acercamientos). C3 puede pasar ese texto en `har_json` al llamar a `RunTheftFilter` para no calcular HAR dos veces.

`RunTheftFilter` devuelve el JSON del filtro (`verdict`, `final`, `confidence`, `reason`, `needs_next_chunk`, …). La tabla de cuándo suprimir, cuando se salga del modo sombra, es la de `docs/THEFT_CANDIDATE_FILTER_C3.md` §4. `exit_code` 20 y `error.retryable: true` se reintenta. `exit_code` 10 se deja la alarma.

Si `needs_next_chunk` es true, C3 vuelve a llamar a `RunTheftFilter` cuando `chunk_{N+1}` esté en MinIO (`next_chunk_status=ready`), o con `session_ended` si la sesión cierra sin ese chunk.

---

## 6. Ejemplo de respuesta del filtro

La forma completa está en `docs/THEFT_CANDIDATE_FILTER_C3.md` §5. El `json` del RPC es ese objeto. `exit_code` viaja al lado, en `JsonReply`, no dentro del JSON.

---

## 7. Tiempos (timing) y despliegue

Al arrancar el contenedor, el servicio **precarga HOI-DETR en GPU** y lanza **inferencias dummy** (`kanvis-harhoi hoi warmup` con `infer_warmup_n` / `infer_warmup_s` en logs; ~15–18 s una vez). Sin eso, la **primera** alarma tras el deploy suele tardar ~2 s más que las siguientes (calentamiento cuDNN/CUDA en el primer forward real). Ese coste **no** debe contarse en cada alarma.

En `RunTheftFilter`, el bloque `timing` incluye:

| Campo | Significado |
|-------|-------------|
| `wall_s` | Tiempo total del chunk |
| `wall_s_excluding_hoi_worker_load` | `wall_s` menos carga del worker HOI **en esta petición** (0 si ya estaba caliente) |
| `har_v3_s` | HAR v3 (poses, CPU; suele ser &lt;1 s) |
| `hoi_infer_s` | Solo inferencia HOI (IPC + GPU), sin pose/crops |
| `hoi.worker_reused` | `true` si el worker del deploy siguió vivo |
| `hoi.worker_ready_s_at_process_start` | Carga del modelo al arrancar el proceso |
| `hoi.worker_ready_s_this_request` | Carga HOI solo si hubo fallo/reinicio en esta llamada |
| `hoi.infer_ipc_batches` / `hoi.batch_size` | Mensajes al worker vs crops por mensaje (`HOI_DETR_BATCH_SIZE`) |
| `hoi.frame_stride` / `hoi.min_wrist_conf` | Menos inferencias en piloto (`HOI_DETR_FRAME_STRIDE`, `HOI_DETR_MIN_WRIST_CONF`) |
| `hoi.gpu_forward_batch_max` | Forward CUDA apilado (`HOI_DETR_GPU_BATCH_MAX`) |

Pasar el JSON de `RunHarV3` en `har_json` evita repetir HAR. Variables `HOI_DETR_*` del `.env` del servidor se inyectan al recrear el contenedor (`./deploy.sh restart --build`), no solo con `docker restart`.
