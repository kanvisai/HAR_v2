# Theft-Candidate Filter Design: HOI-DETR + HAR v3

**Version:** 1.0  
**Status:** Implementation-ready design  
**Audience:** Implementation agent / C3 integration  

This document is the concrete design for the filter specified in `THEFT_CANDIDATE_FILTER_HOI_HAR_SPEC.md`. It locks the open decisions (especially the temporal rule), defines confidence formulas, the hand-combine rule, the next-chunk state machine, the output contract, and a complete scenario table.

---

## 1. Summary of the Product Problem

The existing theft model produces many false positives. Currently C3 uses HAR v3 (hand-to-body approach) as a follow-up. We replace that follow-up with a stronger host-side filter that requires **both**:

1. **HAR v3 body approach** (mandatory gate for any positive verdict).
2. **HOI-DETR per-hand object state** showing a transition from reliable `holding` → reliable visible `empty`.

The filter does **not** detect theft by itself. It only reclassifies an already-fired candidate into one of three verdicts:

| Verdict              | Meaning                                      | Confidence |
|----------------------|----------------------------------------------|------------|
| `false_positive`     | Suppress the alarm                           | Required, (0,1] |
| `tentative_theft`    | Keep as candidate concealment (no stash location yet) | Required, (0,1] |
| `indeterminate`      | Leave the alarm as-is; may need next chunk   | Omitted    |

Operating thresholds (product decision already made):

- Emit `false_positive` only when FP confidence > 0.50.
- Emit `tentative_theft` only when theft confidence > 0.50.
- Otherwise `indeterminate`.

---

## 2. Chosen Temporal Rule (Option A – Short Time-Stable Runs)

### 2.1 Decision

**Adopt Option A: Short consecutive frame runs defined in seconds**, converted to frames using the chunk’s actual `export_fps`.

**Rejected alternatives (and why):**

| Option | Reason for rejection |
|--------|----------------------|
| **B. Retail practical_trace (2 s on / 3 s off)** | 3 s empty window is too long for a typical hide gesture inside an 8 s chunk. Risk of missing real concealments or smearing them into the next chunk. |
| **C. Hybrid 1 Hz** | Adds unnecessary quantization; consecutive-frame runs already give second-level stability when parameters are expressed in time. Slightly more complex to debug against the HOI viewer. |
| **D. Pure alarm-window + next** | Useful as a processing strategy, but the core evidence rule is still needed. We adopt A and then apply the next-chunk early-stop logic on top. |

### 2.2 Parameters (single config block)

All values are in **seconds**. Frames are computed as:

```text
frames = max(1, round(seconds * export_fps))
```

```python
TEMPORAL_CONFIG = {
    # Minimum consecutive evaluable "holding" frames (time)
    "min_holding_s": 1.0,          # ~1.0 s of reliable holding

    # Minimum consecutive evaluable "visible empty" frames (time)
    "min_empty_s": 0.7,            # ~0.7 s of reliable visible empty

    # Early-stop window on the next chunk (time)
    "next_chunk_max_s": 1.5,       # look at most ~1.5 s into next chunk

    # Confidence thresholds
    "confidence_threshold": 0.50,

    # Minimum HOI confidence to treat a frame as reliable evidence
    "min_hoi_conf_holding": 0.65,
    "min_hoi_conf_empty": 0.65,
}
```

**Rationale for the numbers:**

- 1.0 s holding is short enough to catch a quick grab yet long enough to reject single-frame flicker.
- 0.7 s visible empty is enough to confirm the object is gone while still fitting inside typical 8 s chunks (and short last chunks).
- Both scale cleanly between 3 fps (~3 frames / ~2 frames) and 6 fps (~6 frames / ~4 frames).
- `unknown` / occluded / back-view **never** counts as empty.

### 2.3 Phase Detection Algorithm (per hand)

1. Load HOI per-frame labels for the hand: sequence of `(label, confidence)` where label ∈ {`holding`, `empty`, `unknown`}.
2. A frame is **evaluable holding** only if `label == "holding"` **and** `confidence >= min_hoi_conf_holding`.
3. A frame is **evaluable empty** only if `label == "empty"` **and** `confidence >= min_hoi_conf_empty` **and** wrists are considered visible (HOI itself already encodes this; treat non-evaluable reasons as `unknown`).
4. Scan the timeline (alarm chunk, optionally concatenated with the early-stop prefix of the next chunk):
   - Find the **first** run of ≥ `min_holding_frames` consecutive evaluable holding.
   - After that run, look for a later run of ≥ `min_empty_frames` consecutive evaluable empty.
5. If both runs exist and the empty run starts after the holding run → this hand has a valid **holding → visible empty** transition.
6. If the hand ends in holding (or never had a holding run) → record the corresponding FP reason.

**Important:** The holding and empty runs do **not** have to be contiguous; short `unknown` gaps between them are allowed. Only the two evidence runs themselves must be consecutive frames of the required label.

---

## 3. Confidence Formula

We need an explicit, deterministic formula that produces values around 0.90 for clear cases (as illustrated in the spec).

### 3.1 Per-hand scores

For a hand that shows a valid transition:

```text
holding_conf  = average HOI confidence of the frames in the holding run
empty_conf    = average HOI confidence of the frames in the empty run
hand_theft_score = min(holding_conf, empty_conf) * 0.95   # small conservatism
```

For a hand that supports a false-positive reason:

| Reason              | Score basis                                      |
|---------------------|--------------------------------------------------|
| `never_held`        | 1.0 − max holding confidence seen (or 0.90 if no holding frames at all) |
| `still_holding`     | average confidence of the final holding run      |
| `holding_returns…`  | average confidence of the returning holding frames in next-chunk prefix |
| `wrists_not_visible`| 0.70 (default; lower if almost no evaluable frames) |

### 3.2 Final confidence

- For `tentative_theft`: take the **maximum** hand_theft_score among hands that satisfy the transition (independent-hands rule).
- For `false_positive`: take the **minimum** supporting score among the reasons that apply (stricter = more conservative about claiming FP).
- Clamp to [0.01, 0.99]. If the resulting value ≤ 0.50 → force `indeterminate`.

This produces the desired behaviour: clear high-confidence HOI evidence yields ~0.85–0.95; marginal evidence falls into indeterminate.

---

## 4. Hand-Combine Rule (v1)

Exactly the rule suggested in the spec, with one clarification:

1. **Body approach is a global gate.** If HAR v3 reports no hand-to-body approach on the alarm chunk → verdict is always `false_positive` / `no_body_approach` (confidence based on HOI or a default 0.85). No hand can produce `tentative_theft`.

2. If body approach **exists**:
   - If **any** hand has a valid holding→visible-empty transition **and** the next-chunk early-stop (if used) does not show holding returning → candidate `tentative_theft`. Confidence = max of those hands’ theft scores.
   - Else if every evaluable hand supports a clear FP reason (`never_held`, `still_holding`, `wrists_not_visible`, or `holding_returns_next_chunk`) → `false_positive`. Confidence = min of the supporting scores.
   - Else → `indeterminate`.

**Independent hands (product decision):**  
Approach on the left + holding→empty on the right is accepted as `tentative_theft` in v1. The design records the limitation `"cross_hand_approach_object_mismatch"` in the `limitations` array when the approaching hand is not the one that lost the object.

`still_holding` on one hand **does not** cancel a clear transition on the other hand.

---

## 5. Next-Chunk State Machine

```
                    ┌─────────────────────────┐
                    │  Process alarm chunk    │
                    └───────────┬─────────────┘
                                │
              ┌─────────────────▼─────────────────┐
              │ Does any hand show holding →      │
              │ visible empty (or end-of-chunk    │
              │ with wrists not visible after     │
              │ a holding phase)?                 │
              └─────────┬───────────────┬─────────┘
                        │ yes           │ no
                        │               └─► false_positive / never_held
                        │                   or still_holding
                        ▼
              ┌─────────────────────────┐
              │ Body approach present?  │
              └─────────┬───────────────┘
                        │ no  → false_positive / no_body_approach
                        │ yes
                        ▼
              ┌─────────────────────────┐
              │ Alarm chunk ends with   │
              │ visible empty (or       │
              │ wrists not visible)?    │
              └─────────┬───────────────┘
                        │
          ┌─────────────┴─────────────┐
          │ ends visible empty        │ ends wrists_not_visible
          ▼                           ▼
   needs next chunk?            needs next chunk?
   (to confirm object           (to confirm empty
    does not return)             becomes visible)
          │                           │
          ▼                           ▼
   ┌──────────────┐            ┌──────────────┐
   │ Next ready?  │            │ Next ready?  │
   └──────┬───────┘            └──────┬───────┘
          │ no → provisional          │ no → provisional
          │      indeterminate or     │      indeterminate or
          │      tentative_theft      │      false_positive
          │      + needs_next_chunk   │      + needs_next_chunk
          │                           │
          ▼ yes                       ▼ yes
   Look at first next_chunk_max_s
          │
          ├─ holding returns inside window
          │     → false_positive / holding_returns_next_chunk
          │        (early stop – do not scan rest of next chunk)
          │
          ├─ wrists become visible and empty
          │     → tentative_theft
          │
          └─ still not evaluable / still holding
                → false_positive / wrists_not_visible
                  or still_holding
```

**Key rules already fixed by the product:**

- If next chunk is not yet on disk **and** the session is still running → emit provisional result with `"needs_next_chunk": true`. C3 is responsible for re-invoking the filter when `chunk_{N+1}` appears (same pattern as HAR v3).
- If the session has ended and the next chunk simply does not exist → treat as “no next chunk available” and decide with the evidence we have (usually `wrists_not_visible` or keep the provisional tentative if the alarm chunk itself already ended visible-empty).
- Early stop is mandatory: the moment holding reappears inside the prefix, emit `false_positive` and stop.

---

## 6. Processing Pipeline (High-Level)

```
CLI entry: python -m theft_filter.report <alarm_chunk_dir> [--next-chunk <path>] [--config ...]
```

1. **Load metadata**
   - Read `export_fps` from chunk manifest / `frames_meta.json`.
   - Locate session parent (playback_poses, merged.npy) exactly as HAR v3 does.

2. **HAR v3 body approach**
   - Call the existing HAR v3 logic (or read its already-produced JSON if C3 has run it).
   - Obtain boolean `har_v3_body_approach` for the alarm chunk.
   - If false → we can still run HOI for diagnostics, but the final verdict cannot be `tentative_theft`.

3. **HOI-DETR on alarm chunk**
   - Run (or reuse) the existing `object_detection` pipeline on the JPEG frames.
   - Produce per-hand, per-frame labels + confidences.
   - Acceptable to run on all frames at 6 fps (48 frames) for v1. If runtime becomes an issue, subsample to ≥ 3 fps while preserving the second-level temporal rule.

4. **Optional next-chunk HOI**
   - Only if the state machine requires it and the path was supplied.
   - Process at most the first `next_chunk_max_s` seconds; early-stop on first reliable holding.

5. **Per-hand phase analysis** (temporal rule A).

6. **Combine hands + apply body-approach gate**.

7. **Emit single JSON document on stdout** (and exit 0). On hard failure (missing weights, crash) emit a structured error JSON with `"verdict": "indeterminate"` and non-zero exit code.

---

## 7. Output JSON Schema (Contract)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "required": ["chunk_id", "filter", "verdict", "export_fps", "har_v3_body_approach", "hands", "limitations"],
  "properties": {
    "chunk_id": { "type": "string", "examples": ["chunk_003"] },
    "filter": { "const": "theft_candidate_hoi_har_v3" },
    "verdict": {
      "enum": ["false_positive", "tentative_theft", "indeterminate"]
    },
    "confidence": {
      "type": "number",
      "minimum": 0.0,
      "maximum": 1.0,
      "description": "Present only when verdict is false_positive or tentative_theft"
    },
    "reason": {
      "type": "string",
      "enum": [
        "never_held",
        "still_holding",
        "holding_returns_next_chunk",
        "no_body_approach",
        "wrists_not_visible",
        "holding_then_visible_empty",
        "insufficient_evidence",
        "hoi_failure",
        "pose_missing"
      ]
    },
    "needs_next_chunk": { "type": "boolean" },
    "export_fps": { "type": "number" },
    "har_v3_body_approach": { "type": "boolean" },
    "hands": {
      "type": "object",
      "properties": {
        "left":  { "$ref": "#/$defs/hand_detail" },
        "right": { "$ref": "#/$defs/hand_detail" }
      }
    },
    "limitations": {
      "type": "array",
      "items": { "type": "string" },
      "examples": [
        ["hoi_does_not_track_object_identity"],
        ["cross_hand_approach_object_mismatch"]
      ]
    },
    "debug": {
      "type": "object",
      "description": "Optional but recommended for offline comparison with Tk HOI viewer",
      "properties": {
        "holding_run_start_s": { "type": "number" },
        "holding_run_end_s": { "type": "number" },
        "empty_run_start_s": { "type": "number" },
        "empty_run_end_s": { "type": "number" },
        "next_chunk_frames_examined": { "type": "integer" }
      }
    }
  },
  "$defs": {
    "hand_detail": {
      "type": "object",
      "properties": {
        "phases": {
          "type": "array",
          "items": { "enum": ["holding", "empty", "unknown"] }
        },
        "holding_confidence": { "type": "number" },
        "empty_confidence": { "type": "number" },
        "transition": { "type": "boolean" }
      }
    }
  }
}
```

**Minimal example (clear tentative theft):**

```json
{
  "chunk_id": "chunk_003",
  "filter": "theft_candidate_hoi_har_v3",
  "verdict": "tentative_theft",
  "confidence": 0.87,
  "reason": "holding_then_visible_empty",
  "needs_next_chunk": false,
  "export_fps": 6,
  "har_v3_body_approach": true,
  "hands": {
    "left": {
      "phases": ["holding", "empty"],
      "holding_confidence": 0.91,
      "empty_confidence": 0.88,
      "transition": true
    },
    "right": {
      "phases": ["empty"],
      "holding_confidence": 0.0,
      "empty_confidence": 0.80,
      "transition": false
    }
  },
  "limitations": ["hoi_does_not_track_object_identity"]
}
```

---

## 8. Scenario Table (Required Coverage)

| # | Scenario | Next chunk used? | Verdict | Reason | Confidence basis |
|---|----------|------------------|---------|--------|------------------|
| 1 | Never any holding, wrists mostly visible | No | `false_positive` | `never_held` | High (≈0.90) if HOI is confident no holding |
| 2 | Holding the whole chunk | No | `false_positive` | `still_holding` | Avg confidence of holding run |
| 3 | Short holding prefix → visible empty + body approach | No (or yes if ends empty) | `tentative_theft` | `holding_then_visible_empty` | min(holding, empty) × 0.95 |
| 4 | Same as 3 **without** body approach | No | `false_positive` | `no_body_approach` | Default or HOI-based ≈0.85 |
| 5 | Holding then person turns away; no next chunk | No | `false_positive` | `wrists_not_visible` | 0.70 (or lower) |
| 6 | Same as 5; next chunk shows visible empty, no new holding | Yes | `tentative_theft` | `holding_then_visible_empty` | min of original holding + next empty |
| 7 | Same as 5; next chunk shows holding inside prefix | Yes (early stop) | `false_positive` | `holding_returns_next_chunk` | Confidence of returning holding frames |
| 8 | Approach on left, holding→empty on right only | Optional | `tentative_theft` | `holding_then_visible_empty` | Right-hand score; limitation recorded |
| 9 | Both hands holding; only right becomes empty; approach present | Optional | `tentative_theft` | `holding_then_visible_empty` | Right-hand score (left still_holding does not cancel) |
| 10 | Chunk shorter than confirm windows (last chunk 1–2 s) | No | `indeterminate` | `insufficient_evidence` | — |
| 11 | Same physical gesture at 3 fps and 6 fps | — | Same verdict | Same | Temporal rule is time-based |
| 12 | Overlapping chunk boundaries | — | Filter is per-alarm-chunk; deduplication is C3’s responsibility | — | — |
| 13 | Multiple people in frame | — | `indeterminate` (v1) or primary track only (same as HAR v3) | `insufficient_evidence` | Document the choice |
| 14 | HOI crash / missing weights | — | `indeterminate` | `hoi_failure` | Structured error, non-zero exit |
| 15 | Next chunk missing because session ended vs “not ready yet” | — | Session ended → decide with available evidence; not-ready → `needs_next_chunk: true` | varies | — |

---

## 9. Implementation Deliverables Checklist

1. **Design note** – this document.
2. **CLI entry point** – mirror the style of `har_v3_report.py`:
   ```bash
   python -m theft_filter.report /path/to/chunk_003 [--next-chunk /path/to/chunk_004] [--json]
   ```
   Prints exactly one JSON object on stdout.
3. **JSON schema** – as defined in §7 (can be a `.json` file next to the code).
4. **Unit tests (no GPU)** – synthetic per-hand label timelines covering scenarios 1–11. Assert verdict, reason, presence/absence of confidence, and `needs_next_chunk`.
5. **Config block** – single dictionary / YAML with all temporal and confidence parameters (no magic numbers scattered in code).
6. **Real-chunk dry run** – only if weights + sample chunk are available; otherwise document that GPU HOI was not exercised.
7. **Limitations array** – always include at least `"hoi_does_not_track_object_identity"`. Add cross-hand note when applicable.

---

## 10. Residual Risks (Explicitly Acknowledged)

- HOI-DETR does not track object identity. A later `holding` may be a different item. The product rule still treats any return of holding inside the early-stop window as `false_positive`.
- Independent-hands rule can produce a tentative theft when the approaching hand and the emptying hand differ. Recorded in `limitations`.
- Very short last chunks may systematically become `indeterminate`. This is preferred over inventing a theft.
- Multi-person scenes are out of scope for reliable HOI in the current test set → treat as indeterminate in v1.

---

## 11. Suggested First Parameter Sweep (Offline)

On a small labeled set (true hides, shelf returns, never-held, still-carrying):

| Parameter          | Values to try          |
|--------------------|------------------------|
| `min_holding_s`    | 0.8, 1.0, 1.2          |
| `min_empty_s`      | 0.5, 0.7, 1.0          |
| `next_chunk_max_s` | 1.0, 1.5, 2.0          |
| HOI conf floor     | 0.60, 0.65, 0.70       |

Start with the defaults in §2.2; adjust only after measuring precision/recall on the labeled chunks.

---

## 12. Out of Scope (Reminder)

- Stash location (pocket / jacket / bag).
- Retraining or replacing the upstream theft model.
- Object re-identification.
- Moving the filter into Triton or a new container.
- Changing the HAR v3 JSON contract for other consumers.
- Forcing the camera export rate; the filter only consumes whatever `export_fps` the chunk reports.

---

**End of design.**  
This document is sufficient for an implementation agent to produce the CLI, the temporal engine, the unit tests, and the C3 integration points without further product clarification on the open items of the original specification.
