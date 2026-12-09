# Integration notes (step 0)

- Input is one chunk directory: `frames/*.jpg`, `poses_full.npy`, and usually `frames_meta.json`. The session parent is `chunk_dir.parent` (same layout MinIO stores per chunk).
- `export_fps` comes from `frames_meta.json` (`export_fps` or `process_fps`). If the manifest is missing, the loader falls back to 3 fps.
- Frame time is `clip_time_seconds` when present, otherwise video index or `order / export_fps` (`handobj.io.session_loader.frame_ts_ms`).
- HAR v3 `from_s` / `to_s` are treated as session time when they overlap the alarm window, otherwise as chunk-relative and shifted by the first frame time.
- HOI uses `analyze_session` on that chunk only, with the 2-frame temporal smoother and `practical_trace` turned off, so the filter sees per-frame fused labels.
- The next chunk, when present as `chunk_{N+1}` beside this one, is inferred only for about the first 3.3 s. There is no mid-batch early stop inside HOI yet; the decision still ignores holding that starts after the 1.33 s onset window.
- Production filter config (`theft_filter/run.py` `_hoi_config`) enables **only HOI-DETR** (heuristic / OWL-ViT / VLM off). Optional `HOI_DETR_FRAME_STRIDE` and wrist confidence env vars reduce GPU calls.
- C3 should log this JSON in shadow mode and not suppress alarms until a labelled review.
