# Kanvis data contract (handobj MVP)

## Session layout (Kanvis)

```
<session_uuid>/
  chunk_001/
    poses_full.npy      # (T, 8, 2|3)
    frames/*.jpg
    frames_meta.json
    meta.json
  chunk_001_fixed/      # opcional: poses corregidas → sustituye chunk_001
  chunk_002/
    ...
```

Si existe `chunk_NNN_fixed` con `poses_full.npy` + `frames/`, el loader y MinIO materialize usan **esa** carpeta pero el id lógico sigue siendo `chunk_NNN` (gRPC, visor, JSON).

## Pose layout (8 joints, not COCO-17)

| Index | Joint |
|-------|--------|
| 0–1 | shoulders L/R |
| 2–3 | elbows L/R |
| 4–5 | wrists L/R |
| 6–7 | hips L/R |

Coordinates: normalized 0–1. **Dense JPEG export** (`clip_buffer_dense_export`) → map with **video** space (× width/height). Legacy sparse → letterbox (640) when needed.

## Timeline

- One `FrameItem` per manifest JPEG, sorted by `clip_time_seconds` or `order / export_fps`.
- Overlapping timestamps deduplicated.

## Triton / datos_limpios clip layout

```
<clip_id>/
  clip.mp4
  meta.json
  pose_bundle.json
  user_0/
    poses_full.npy
    valid_mask.npy   # opcional; filas inválidas se omiten
    poses.npy
```

Open the **clip folder** (not only `user_0/`). Default track: `user_0` if several exist.

By default only **~6 frames per second** of video are analyzed (`loader.video_sample_fps` in config), not every frame.

Coordinates: normalized 0–1 in **video** space (× width/height).

## Loader code

See `handobj/io/session_loader.py` — `load_session()`, `load_triton_clip()`, `load_video_clip()`.