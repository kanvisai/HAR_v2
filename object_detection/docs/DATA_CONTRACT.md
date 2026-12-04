# Kanvis data contract (handobj MVP)

## Session layout

```
<session_uuid>/
  chunk_001/
    poses_full.npy      # (T, 8, 2|3)
    frames/*.jpg
    frames_meta.json
    meta.json
  chunk_002/
    ...
```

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

## Loader code

See `handobj/io/session_loader.py` — `load_session()`, `load_video_clip()`.