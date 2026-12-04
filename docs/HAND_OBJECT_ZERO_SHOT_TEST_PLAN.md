# HAND_OBJECT_ZERO_SHOT_TEST_PLAN.md

**Project:** Kanvis – offline hand-held object analysis (zero-shot)
**Audience:** implementation agent
**Status:** experimental test, NOT production integration
**Language of code/comments/reports:** English

---

## 0. TL;DR for the agent

Build a standalone, offline Python tool that, for a given Kanvis session (a set of 8-second chunks, each with a pose `.npy` and 24 JPEG frames at 3 fps), answers:

1. **For each frame and each hand of the target person: is the hand holding an object?** (`holding` / `empty` / `unknown`)
2. **If an object is held: where is it in every frame, and where was it last seen?** (track)
3. **What happened to it?** (`returned_to_shelf` / `placed_in_basket` / `concealed_probable` / `still_in_hand` / `undetermined`)

Constraints:
- **No training, no fine-tuning.** Only pretrained models used zero-shot.
- Runs **rarely** (≈ a few sessions/day, after the existing filters). Compute cost is not a concern; correctness and explainability are.
- **Must not touch the live pipeline** (C1/C2/C3, Triton, ByteTrack, exporters). Read-only access to the chunk storage.
- **No video or frames may leave the machine** (no external APIs). All models run locally.

Then build a small labeled test set and **measure** each component. Do not report numbers you did not measure.

---

## 1. Hard rules

1. Do not modify any file in the production Kanvis repository. Create a new, separate directory/repo: `kanvis_handobj/`.
2. Do not import production modules at runtime except, if strictly needed, pure data-format helpers (copy them instead if possible).
3. Read-only access to MinIO / chunk storage. Copy the test sessions to a local working folder first.
4. No cloud APIs for images (no OpenAI/Gemini/Claude/etc. vision calls). Local open-weight models only.
5. The GPU (RTX 5090) is shared with production Triton. Before loading any model:
   - check free VRAM (`nvidia-smi --query-gpu=memory.free --format=csv`),
   - load **one model at a time**, run it over all frames, cache results to disk, then **unload** it (`del model; torch.cuda.empty_cache()`),
   - if free VRAM < model requirement + 2 GB margin, wait or fall back to CPU. Never cause OOM in Triton.
6. Every stage writes its results to a cache (JSON/NPZ) so stages can be re-run independently.
7. If a model cannot be installed (e.g., build issues on Blackwell/sm_120), document it in `RESULTS.md`, continue with the remaining components, and do not fake its outputs.
8. Never invent metrics. Every number in `RESULTS.md` must come from a script in this repo with its command line logged.

---

## 2. Phase 0 — Data discovery (mandatory, do first)

The exact data format is **not** fully known by the author of this plan. Discover and document it before writing any analysis code.

### 2.1 Tasks
1. Locate where session chunks are stored (MinIO bucket / local path). List 3 example sessions.
2. For one session, list all chunks and their files. Record naming conventions.
3. For each chunk, inspect the `.npy`:
   - `shape`, `dtype`
   - what each axis means (frames × persons × keypoints × (x, y, conf)?), or a structured/dict array
   - keypoint layout. **Assumption to verify:** COCO-17 (YOLO pose): `5/6` shoulders L/R, `7/8` elbows L/R, `9/10` wrists L/R, `11/12` hips L/R.
   - coordinates: absolute pixels or normalized? Which resolution?
   - timestamps: are there per-frame timestamps? (monotonic clock is the universal temporal axis in Kanvis)
   - person identity: is the NPY per `person_id` / per session, or per camera with multiple people?
   - effective sampling rate of the NPY (expected ~12–15 fps)
4. For the 24 JPEGs of a chunk:
   - resolution, naming, embedded or sidecar timestamps
   - how they map to the 8 s window (assume 3 fps ⇒ every ~333 ms; verify)
5. **Alignment:** determine how to map each JPEG to the closest NPY sample. Measure the alignment error (ms) on at least one session.
6. Check chunk continuity: gaps or overlaps between consecutive chunks? Deduplicate by timestamp if they overlap.
7. Check whether the person bbox is available (in the NPY or metadata). If not, derive it from keypoints (min/max of confident keypoints + 15 % margin).

### 2.2 Deliverable
`docs/DATA_CONTRACT.md` describing exactly the above, with a code snippet that loads one chunk, plus a debug image: one JPEG with the aligned skeleton drawn on top. **Visually verify the skeleton sits on the person.** If alignment cannot be established, STOP and report.

---

## 3. Architecture

```
kanvis_handobj/
  README.md
  pyproject.toml / requirements-*.txt   # separate envs if needed (see §9)
  configs/default.yaml
  docs/DATA_CONTRACT.md
  src/handobj/
    io/session_loader.py        # chunks -> SessionClip
    geometry/hand_roi.py        # hand ROI from keypoints
    geometry/body_zones.py      # pocket/torso/bag zones from keypoints
    quality/sharpness.py        # frame/ROI sharpness
    judges/base.py              # common Judge interface + output schema
    judges/hands23_judge.py     # Judge A
    judges/vlm_judge.py         # Judge B
    judges/sam3_verifier.py     # Judge C (mask verification)
    fusion/fuse.py              # per hand-frame decision
    tracking/sam3_tracker.py    # track mode 1: SAM3 video propagation
    tracking/redetect_assoc.py  # track mode 2: re-detection + association
    scene/zones_sam3.py         # basket/trolley/shelf masks (text prompts)
    events/infer_events.py      # final event logic
    viz/overlay.py              # annotated frames / mp4 / gif
    viz/report_html.py          # per-session HTML report
    eval/label_tool.py          # minimal labeling tool
    eval/metrics.py
  scripts/
    run_session.py
    run_batch.py
    eval_judges.py
    eval_tracking.py
    eval_events.py
  tests/
  outputs/<session_id>/...
```

### 3.1 Core data structures

```python
@dataclass
class FrameItem:
    session_id: str
    chunk_id: str
    frame_idx_global: int      # index over the whole session (3 fps timeline)
    ts_ms: int                 # monotonic timestamp
    image_path: str
    kpts: np.ndarray | None    # (17, 3) aligned keypoints for the target person, or None
    person_bbox: tuple | None  # x1, y1, x2, y2 in image pixels

@dataclass
class SessionClip:
    session_id: str
    frames: list[FrameItem]    # sorted by ts_ms, deduplicated
    npy_dense: np.ndarray      # full-rate keypoints (for motion timing), with ts array
    npy_ts_ms: np.ndarray
```

### 3.2 Common judge output schema (one record per frame × hand)

```json
{
  "session_id": "...",
  "frame_idx_global": 37,
  "ts_ms": 123456789,
  "hand": "left|right",
  "judge": "hands23|vlm|sam3",
  "label": "holding|empty|unknown",
  "score": 0.0,
  "obj_bbox_xyxy": [x1, y1, x2, y2] ,
  "extra": {}
}
```
`obj_bbox_xyxy` is always in **full-frame pixel coordinates** (map back from crops). `null` when no object.

---

## 4. Phase 1 — Session loader

1. Load all chunks of a session, sort by timestamp, deduplicate overlaps.
2. Build the 3 fps image timeline (`frames`) and keep the dense NPY timeline separately.
3. For each frame, take the nearest NPY sample (|Δt| ≤ 70 ms, else `kpts=None`). Optionally linear-interpolate between the two nearest samples if both are confident.
4. Target person: if the session contains a single `person_id`, use it. Otherwise accept `--person-id` from CLI.

**Tests:** `tests/test_loader.py` — monotonic timestamps, no duplicates, alignment error stats printed, frame count ≈ 24 × n_chunks (minus overlaps).

---

## 5. Phase 2 — Hand ROI and frame quality

### 5.1 Hand ROI (per hand, per frame)

```python
def hand_roi(kpts, side, img_w, img_h, cfg):
    E = kpts[7 if side == "left" else 8]   # elbow
    W = kpts[9 if side == "left" else 10]  # wrist
    if W.conf < cfg.min_wrist_conf:
        return None
    if E.conf >= cfg.min_elbow_conf:
        v = W.xy - E.xy
        L = np.linalg.norm(v)
        center = W.xy + cfg.palm_offset * v          # default palm_offset = 0.35
        size = np.clip(cfg.roi_scale * L, cfg.roi_min, cfg.roi_max)  # roi_scale=2.5, min=48, max=220 px
    else:
        H = person_bbox_height
        center = W.xy
        size = np.clip(cfg.roi_scale_fallback * H, cfg.roi_min, cfg.roi_max)  # ~0.18*H
    return square_box(center, size, clamp_to=(img_w, img_h))
```

Also produce a **context crop**: the person bbox expanded by 20 % (used by Hands23 and the VLM).

Upscaling for model input: **bicubic only** (×3–4, so the hand crop is ≥ 224 px). **Do not use generative super-resolution** (Real-ESRGAN, diffusion SR) — it can hallucinate objects.

### 5.2 Sharpness
Variance of Laplacian on the hand ROI. Store it per hand-frame. Used to (a) choose the best seed frame for tracking, (b) analyze failures. Do not discard frames for being blurry in the main run; just record it.

### 5.3 Motion timing from dense NPY
Compute per-hand wrist speed and the distance from wrist to body zones (§10.1) on the dense NPY timeline. This gives finer temporal resolution than the 3 fps images and is used to time events (e.g., "wrist reached hip at t=…") between image frames.

**Tests:** `tests/test_hand_roi.py` — synthetic keypoints → expected box; ROI always inside image; None when wrist conf low.
**Debug output:** grid image of all hand crops of one session (`outputs/<sid>/debug/hand_crops_grid.jpg`). Inspect visually.

---

## 6. Phase 3 — Judges (zero-shot)

Each judge runs over **all** hand-frames of the session (it is cheap enough at 3 fps: a 2-minute session ≈ 360 frames × 2 hands), writes `outputs/<sid>/judges/<judge>.jsonl`, then unloads its model.

### 6.1 Judge A — Hands23 hand-object detector

- Repo: `https://github.com/EvaCheng-cty/hands23_detector` (Detectron2, NeurIPS 2023, "Towards a richer 2D understanding of hands at scale"). Pretrained weights are provided by the authors (`model_hands23.pth`).
- Input: the **context crop** (person bbox + 20 %), upscaled so the person is ~600–800 px tall.
- Output per detected hand: hand bbox, side, contact state, object bbox.
- Matching: assign each Hands23 hand to our left/right wrist by (1) predicted side and (2) distance of the hand-box center to our wrist keypoint (must be inside the hand ROI). If no match → `unknown`.
- Mapping to our label:
  - contact state = portable/held object **and** obj_bbox present → `holding`
  - no contact / self contact → `empty`
  - stationary-object contact (e.g., touching shelf) → `empty` for "holding" purposes, but keep `extra.contact="stationary"` (useful for pick events)
  - otherwise → `unknown`
- Record the raw contact-state strings in `extra` (do not hardcode assumptions; print the set of observed values in Phase 0/3 logs and adjust the mapping in config).
- Install risk: Detectron2 must be built from source against the installed PyTorch/CUDA. On RTX 5090 (Blackwell, sm_120) this needs a recent PyTorch with CUDA ≥ 12.8. **If the GPU build fails, run Hands23 on CPU** (acceptable: offline, few sessions/day). Document which one was used.
- Optional (only if time allows and weights are public): HOI-DETR (arXiv 2606.17384, 2026) reports large gains over Hands23 on Hands23/HOIST/FineBio. Check whether a checkpoint is released; if so, add as Judge A2 with the same interface.

### 6.2 Judge B — Local VLM

- Model: a local open-weight VLM with grounding (bbox output), e.g. **Qwen3-VL-8B-Instruct** (or the best Qwen-VL size that fits in free VRAM; verify current availability on Hugging Face). Serve with `transformers` or `vLLM`, `temperature=0`.
- Input: two images — (1) the upscaled **hand ROI**, (2) the **context crop** with the hand ROI drawn as a rectangle.
- Prompt (exact, versioned in `configs/prompts/vlm_v1.txt`):

```
You are analyzing CCTV footage from a supermarket, viewed from a ceiling camera.
Image 1 is a zoomed crop around the person's {side} hand. Image 2 shows the whole
person; the red rectangle marks the same hand region.

Question: Is this hand currently holding an object (a product, package, bottle,
can, bag, phone, wallet, or anything else that is not part of the body or clothing)?

Rules:
- Answer "unknown" if the hand is not visible, heavily occluded or too blurry.
- Do not guess. Touching a shelf is not holding.
- If holding, give the bounding box of the held object in Image 1 pixel coordinates.

Respond ONLY with JSON:
{"label": "holding" | "empty" | "unknown",
 "confidence": 0.0-1.0,
 "object_bbox": [x1, y1, x2, y2] or null,
 "object_description": "short text or null"}
```

- Parse strictly. Invalid JSON → retry once with "Return valid JSON only." → else `unknown`.
- Map `object_bbox` from crop coordinates back to full-frame (account for upscaling). Check the coordinate convention of the chosen model (absolute vs. normalized 0–1000) and convert.
- A `holding` without a valid bbox is downgraded to `unknown`.
- Also run a **consistency probe** on a 10 % sample: same input, prompt with "Is this hand empty?" phrasing; log agreement rate (hallucination indicator).

### 6.3 Judge C — SAM3 mask verifier

Not an independent detector; it validates candidate boxes from A/B.

- Model: Meta **SAM 3** (or SAM 3.1 if available as a drop-in) via Hugging Face `transformers` (`facebook/sam3`; gated — request access first). Check the docs for the exact classes for image segmentation with box prompts and text prompts.
- For each candidate box (from A or B), prompt SAM3 with the box on the **full-resolution frame** (or a generous crop) → object mask.
- Also obtain the **person mask** (box prompt = person bbox, or text prompt "person" and pick the instance overlapping the target bbox).
- Validity checks (thresholds in config):
  1. mask area within `[area_min, area_max]` relative to hand ROI area (e.g., 2 %–80 %)
  2. mask is near the hand: min distance from mask to wrist keypoint ≤ `0.6 × forearm length`
  3. mask is **not** mostly person/clothing: IoU(mask, person_mask_without_hand_roi) small — careful: SAM's person mask may include the held object; use the overlap with the *arm/torso area outside the hand ROI* as the test.
  4. mask is not shelf: overlap with the shelf mask (§10.2) < 50 %
- Output: `holding` (valid mask) / `empty` (box given but mask invalid) / `unknown` (no candidate box). Save masks as RLE in `outputs/<sid>/masks/`.

### 6.4 Fusion (per hand-frame)

```
holding  if (A == holding or B == holding) and C validates at least one of their boxes
empty    if A == empty and B == empty
unknown  otherwise
```
Store `fused.jsonl` with the chosen box (prefer the box with the best C mask; tie → B's box) and which judges agreed. Make the rule configurable; Phase 8 evaluates alternatives (A-only, B-only, A∧B, A∨B, with/without C).

Temporal smoothing (optional, evaluate both): a hand state flip that lasts a single frame (333 ms) surrounded by the opposite state is set to `unknown`.

---

## 7. Phase 4 — Object tracking

The images are at **3 fps**, so objects can move a lot between frames. Implement two modes and compare them in Phase 8.

### 7.1 Mode 1 — SAM3 video propagation
- Seed: the `holding` hand-frame with the highest combined confidence and sharpness.
- Prompt the SAM3 video tracker (`Sam3TrackerVideoModel` in `transformers`; box prompt on the seed frame) and propagate **forward and backward** over the whole session image sequence.
- Per frame store: mask (RLE), area, centroid, SAM presence/score.
- If the session has multiple distinct holding episodes (holding → empty → holding), seed each episode separately and give each its own `object_id`.

### 7.2 Mode 2 — Re-detection + association (tracking-by-detection)
- Use the fused per-frame boxes (§6.4) as detections.
- Associate across frames with a cost combining: (a) appearance similarity of the object crop (DINOv2 or CLIP embeddings, cosine), (b) consistency with the hand that holds it (same hand, or hand-to-hand transfer when both hands are close), (c) spatial distance normalized by forearm length.
- Hungarian matching per frame; start a new `object_id` when cost > threshold.

### 7.3 Output
`outputs/<sid>/tracks.json`:
```json
{"object_id": 1, "hand_first": "right", "first_ts_ms": ..., "last_seen_ts_ms": ...,
 "frames": [{"frame_idx_global": 12, "bbox": [...], "mask_rle": "...", "hand": "right|left|none", "score": 0.83}, ...]}
```

---

## 8. Phase 5 — Scene zones

### 8.1 Body zones (from keypoints, per frame)
- `pocket_left/right`: disk around the hip keypoint (11/12) with radius ∝ torso length.
- `torso_front`: polygon shoulders–hips.
- `back/bag`: optional; only if a bag is detected (SAM3 text prompt "backpack", "handbag" on the person crop).

### 8.2 Static/scene zones (SAM3 text prompts on a few frames)
- `"shopping basket"`, `"shopping trolley"` (person-attached; segment per frame or track like an object)
- `"shelf"`, `"refrigerator display"` (static per camera; segment once per session on the sharpest frame)

Store the masks; render them in the debug overlay so a human can check them.

---

## 9. Phase 6 — Event inference

For each tracked object:

1. Find the **disappearance frame** `t_d`: first frame after which the object is not detected for ≥ `N_miss` consecutive frames (default 3 ≈ 1 s).
2. Location at last sighting: which zone does the last mask/bbox overlap most (shelf / basket / pocket / torso / bag / none)?
3. Hand state after `t_d`: fused state of the holding hand in the next `N_after` frames (default 6 ≈ 2 s), counting only frames where the hand is visible.
4. Use dense NPY to refine timing: did the wrist enter a body zone between the last image with the object and `t_d`?

Rules (configurable, first version):

| Last seen at | Hand after | Event |
|---|---|---|
| shelf | empty | `returned_to_shelf` |
| basket/trolley | empty | `placed_in_basket` |
| pocket/torso/bag (or wrist entered body zone before t_d) | **visible and empty** | `concealed_probable` |
| any | holding (same object, appearance match) | `still_in_hand` |
| hand not visible after t_d / person left frame | — | `undetermined` |
| not disappeared by end of session | — | `still_in_hand` |

Key principle: **disappearance alone is NOT concealment** (body rotation, occlusion). `concealed_probable` requires seeing the hand empty afterwards.

Output `outputs/<sid>/events.json` with, per event: object_id, hand, type, t_start/t_end, evidence (frame indices, zone overlaps, judge agreement), and a confidence.

---

## 10. Phase 7 — Visualization and report

1. `overlay.py`: per frame, draw skeleton, hand ROIs (color by fused state), object mask/bbox with `object_id`, zones (semi-transparent). Export `overlay.mp4` (3 fps) and `overlay.gif`.
2. `report_html.py`: single self-contained HTML per session: timeline strip (per hand: holding/empty/unknown over time), event list with thumbnails, per-judge disagreement highlights, runtime and VRAM per stage.
3. A human must be able to understand why each event was produced from the report alone.

---

## 11. Phase 8 — Test set, labeling and evaluation

### 11.1 Test set
Select **40 sessions** (adjust if not available), stratified:
- 15 confirmed thefts (concealment)
- 15 current false positives of the hand-to-body / pocket filter (hand to pocket/torso without theft: phone, wallet, scratching, adjusting clothes)
- 10 normal shopping (pick → basket, pick → return to shelf)

Record the list in `eval/testset.csv` (session_id, category, camera_id, notes). Include several cameras and lighting conditions.

### 11.2 Labeling
`eval/label_tool.py`: minimal local tool (OpenCV window or a tiny local HTML page) that shows hand ROI + context frame and accepts keys:
- per hand-frame: `h` holding, `e` empty, `o` occluded/not visible, `s` skip
- per session: event labels (object, type, approx. time)

Label **all** hand-frames for at least 10 sessions (dense), and a random sample of ≥ 1000 hand-frames overall. Optionally pre-annotate with the fused output to speed up, but the labeler must confirm each item (log whether pre-annotation was changed).

Store labels in `eval/labels/*.jsonl`. Never mix labels with predictions.

### 11.3 Metrics
**Holding classification (per hand-frame, on frames labeled h/e):**
- Precision, recall, F1 for `holding`; accuracy
- **Abstention rate** (`unknown` predictions) and metrics on non-abstained items
- Per judge (A, B, C-assisted), per fusion rule, per category, per camera
- Breakdown by ROI size bucket (hand ROI px) and sharpness bucket

**Tracking (on dense-labeled sessions with a held object):**
- Fraction of labeled "holding" frames where the tracked bbox center lies inside the labeled hand ROI (proxy for correct localization)
- ID switches / fragmentations per object
- Mode 1 vs Mode 2

**Events (per session):**
- Confusion matrix predicted vs labeled event type
- Key business metrics:
  - on the 15 FP sessions: how many get "hand empty at approach" → could be safely suppressed?
  - on the 15 theft sessions: how many keep `concealed_probable` (must stay high)?

**Cost:** wall time per session per stage, peak VRAM per model (log `torch.cuda.max_memory_allocated`).

### 11.4 Ablations (only after the baseline works)
- ROI scale (`roi_scale` 2.0 / 2.5 / 3.0), palm offset (0.2 / 0.35 / 0.5)
- Upscale factor (×2 / ×3 / ×4)
- VLM prompt v1 vs v2 (e.g., with/without context image)
- Fusion rules (§6.4)
- With/without temporal smoothing

### 11.5 Proposed go/no-go criteria (author to confirm)
- Fused `holding` precision ≥ 0.90 with abstention ≤ 35 % on non-occluded hand-frames
- On FP sessions: ≥ 50 % correctly identified as "empty hand at body approach"
- On theft sessions: ≤ 1 of 15 wrongly turned into "empty hand at body approach"
- Runtime ≤ 10 min per 2-minute session on the 5090 without disturbing Triton

---

## 12. Testing (software)

- `pytest` unit tests: loader alignment, ROI geometry, coordinate mapping crop↔frame (round-trip within 1 px), fusion truth table, event rules on synthetic tracks.
- Integration test: `scripts/run_session.py --session <one_small_session> --stages all` must complete end-to-end and produce all outputs.
- Smoke test per judge on 5 frames with a printed sample of outputs.
- Determinism: VLM at temperature 0; fixed seeds; two runs on the same session must give identical `fused.jsonl` (report any non-determinism).

---

## 13. CLI

```bash
# one session, all stages, caching
python scripts/run_session.py --session-id <SID> --person-id <PID?> \
  --stages load,roi,hands23,vlm,sam3verify,fuse,track,zones,events,viz \
  --config configs/default.yaml --out outputs/

# re-run only fusion + events after changing thresholds
python scripts/run_session.py --session-id <SID> --stages fuse,track,events,viz

# batch over the test set
python scripts/run_batch.py --testset eval/testset.csv

# evaluation
python scripts/eval_judges.py   --labels eval/labels --preds outputs/ --report eval/judges.md
python scripts/eval_tracking.py --labels eval/labels --preds outputs/ --report eval/tracking.md
python scripts/eval_events.py   --labels eval/labels --preds outputs/ --report eval/events.md
```

---

## 14. Environments

Use separate envs if dependencies conflict (likely):
- `env-core`: numpy, opencv, pydantic, pyyaml, pytest, transformers (SAM3), torch (CUDA 12.8+ for sm_120)
- `env-hands23`: detectron2 built from source (GPU if possible, else CPU)
- `env-vlm`: transformers or vLLM for the chosen VLM

Stages communicate only via files in `outputs/`, so each env can run its own stage. Log exact package versions per env in `RESULTS.md`.

---

## 15. Execution order and milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | Data contract | `DATA_CONTRACT.md` + skeleton overlay image visually verified |
| M1 | Loader + ROI | Hand crop grid of one session looks right |
| M2 | Judge B (VLM) | jsonl for one session; 20 outputs eyeballed |
| M3 | Judge A (Hands23) | jsonl for one session (GPU or CPU) |
| M4 | Judge C + fusion | fused.jsonl + overlay with masks |
| M5 | Labeling | ≥ 1000 hand-frames labeled, 10 sessions dense |
| M6 | Judge evaluation | `eval/judges.md` |
| M7 | Tracking + zones + events | events.json for all test sessions |
| M8 | Full evaluation | `RESULTS.md` |

Start with the VLM judge (M2) because it has the fewest install risks; this gives an early signal on whether the image resolution is sufficient at all.

---

## 16. Final deliverable: `RESULTS.md`

Must contain:
1. What was implemented, what was not, and why.
2. Environment and model versions.
3. Tables for §11.3 metrics with the exact commands that produced them.
4. Failure gallery: ≥ 15 annotated examples of wrong decisions, grouped by cause (resolution, blur, occlusion, ceiling angle, color similar to clothing, VLM hallucination, SAM drift at 3 fps, ...).
5. Answer explicitly:
   - Is 3 fps enough for tracking, or does the object usually jump too far between frames?
   - Which judge is most reliable on Kanvis cameras?
   - How many of the current hand-to-body FPs would be removed by "empty hand at body approach", and at what cost in theft recall?
   - Recommendation: go / no-go / what extra data would be needed (e.g., higher-resolution main stream, higher fps around the event).

Do not round numbers in favor of a conclusion. If results are inconclusive, say so.
