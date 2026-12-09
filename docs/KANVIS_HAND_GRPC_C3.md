# Integración C3 — servicio gRPC HAR v3 + filtro HOI

Documento para el orquestador **C3**. El contenedor sustituye las llamadas por proceso al CLI. El JSON de cada método es el mismo que ya devuelven `har_v3_report.py` y `theft_filter.cli`.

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

La imagen no lleva los pesos de HOI-DETR ni el entorno `codetr`. Hay que montarlos.

```bash
docker run --gpus all --rm -p 50051:50051 \
  -e MINIO_ENDPOINT=minio.interno:9000 \
  -e MINIO_ACCESS_KEY=... \
  -e MINIO_SECRET_KEY=... \
  -e MINIO_SECURE=0 \
  -e HOI_DETR_ROOT=/opt/HOI-DETR \
  -e HOI_DETR_CHECKPOINT=/opt/HOI-DETR/checkpoints/epoch_5.pth \
  -e HOI_DETR_PYTHON=/opt/hoi-python/bin/python \
  -e HOI_DETR_DEVICE=cuda:0 \
  -v /ruta/HOI-DETR:/opt/HOI-DETR:ro \
  -v /ruta/miniforge3/envs/codetr:/opt/hoi-python:ro \
  kanvis-harhoi:1.0.0
```

`MINIO_ENDPOINT` es `host:puerto`, sin `http://`. `MINIO_SECURE=1` si el endpoint es HTTPS.

El intérprete montado tiene que ser el de `codetr` (mmdet), no el Python del contenedor. El servidor gRPC usa el Python de la imagen. HOI-DETR lo lanza como proceso hijo con `HOI_DETR_PYTHON`.

Arranque rápido en el servidor GPU:

```bash
cd object_detection/service
cp .env.example .env   # MinIO + rutas HOI-DETR
./deploy.sh up --build
./deploy.sh smoke <session_id> chunk_003
```

`./deploy.sh smoke-local` corre los tests sin MinIO. `./deploy.sh down` para el contenedor.

También existe `docker-compose.yml` con las mismas variables.

---

## 3. Claves en MinIO

El prefijo es la sesión. El chunk es una carpeta debajo. El servicio reconstruye en disco el layout que ya usa el loader:

```text
{session_prefix}/chunk_003/frames/*.jpg
{session_prefix}/chunk_003/poses_full.npy
{session_prefix}/chunk_003/frames_meta.json
{session_prefix}/chunk_003/meta.json
{session_prefix}/playback_poses.json     # opcional
{session_prefix}/merged.npy              # opcional
```

Ejemplo de llamada: `bucket=pilot`, `session_prefix=sessions/6f0c2a`, `chunk_id=chunk_003`.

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
