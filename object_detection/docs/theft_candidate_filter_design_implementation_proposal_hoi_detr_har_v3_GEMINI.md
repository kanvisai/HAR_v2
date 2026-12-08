# Theft-Candidate Filter (HOI-DETR + HAR v3): Design & Implementation Proposal

**Status:** Proposed Architecture (v1)  
**Scope:** Host-side post-trigger filter invoked by orchestrator **C3** after the theft model fires on an alarm chunk.  
**Out of Scope:** Stash-location classification (pocket/bag/jacket), object re-identification, Triton deployment, and theft-model retraining.

---

## 1. Executive Summary & Architectural Overview

This document defines the implementation design for the `theft_candidate_hoi_har_v3` host-side filter. Its sole responsibility is to reclassify an already-fired theft alarm into one of three verdicts:

- **`tentative_theft`** (confidence $> 0.50$): Keep alarm for downstream review / future stash-location filter.
- **`false_positive`** (confidence $> 0.50$): Suppress alarm.
- **`indeterminate`** (no `confidence` field): Insufficient, contradictory, or pending evidence; C3 leaves the alarm unchanged and optionally re-invokes when `chunk_{N+1}` is ready.

### Processing Pipeline

```text
C3 Trigger (chunk_00N/, optional chunk_00{N+1}/)
        │
        ▼
[1. Manifest & Health Check] ──► Read export_fps, pose files, frame list
        │                         (Missing/corrupt inputs -> indeterminate)
        ▼
[2. HAR v3 Body-Approach Gate] ─► Run/read HAR v3 on alarm chunk
        │                         (No body approach -> false_positive: no_body_approach)
        ▼
[3. HOI-DETR Inference] ────────► Per-frame, per-hand {holding, empty, unknown} + probs
        │                         (Alarm chunk + optional lookahead prefix of next chunk)
        ▼
[4. Per-Hand Temporal FSM] ─────► Independent evaluation of Left and Right hands
        │                         (FPS-invariant time windows + early-stop check)
        ▼
[5. Two-Hand Combiner & Scorer] ► Deterministic verdict, calibrated confidence, JSON output
```

---

## 2. Temporal Rule Selection (§4)

### Adopted Choice: Option D (Alarm-Window + Next-Chunk Prefix) with an FPS-Invariant Hysteresis State Machine

We adopt **Option D**, implemented via a **time-windowed, flicker-tolerant state machine** operating on the alarm chunk concatenated with the early-stop prefix of `chunk_{N+1}` (when available).

All temporal thresholds are defined in **wall-clock seconds** and converted to frame counts using `export_fps` from `frames_meta.json`:

$$N_{\text{frames}}(t) = \max\left(1, \lceil t \cdot \text{export\_fps} \rceil\right)$$

#### Why Other Options Were Rejected

| Option | Reason for Rejection |
| :--- | :--- |
| **A. Strict Consecutive Frame Runs** | Brittle to single-frame HOI-DETR flicker or brief 1-frame `unknown` occlusions, especially at 6 fps. |
| **B. Retail `practical_trace` (2 s on / 3 s off)** | A 3 s release window is too slow for an 8 s chunk (a concealment at $t = 5.5\text{ s}$ cannot confirm empty before chunk end), and a 2 s confirm window misses fast 1.0–1.5 s grab-and-stash gestures. |
| **C. 1 Hz Bucketing** | Quantizing to 1 s bins introduces boundary-alignment jitter between 3 fps and 6 fps, and marking an entire second as `holding` from a single frame is overly sensitive to 1-frame false positives. |

### Per-Hand Temporal State Machine

Each hand ($h \in \{\text{left}, \text{right}\}$) is evaluated independently over its frame sequence $f_0, f_1, \dots, f_{T-1}$, where each frame has a fused HOI label $y_t \in \{\text{holding}, \text{empty}, \text{unknown}\}$ and class probability $p_t \in [0, 1]$.

#### States
1. **`INIT`**: No confirmed holding yet.
2. **`CONFIRMED_HOLDING`**: The hand has accumulated at least $N(t_{\text{hold}})$ `holding` frames without a non-holding gap exceeding $N(t_{\text{gap}})$ frames.
3. **`OCCLUDED_AFTER_HOLDING`**: After `CONFIRMED_HOLDING`, the hand enters `unknown` (e.g., person turns away) for longer than $N(t_{\text{gap}})$ without confirming `empty`.
4. **`CONFIRMED_EMPTY`**: After `CONFIRMED_HOLDING` (or `OCCLUDED_AFTER_HOLDING`), the hand accumulates at least $N(t_{\text{empty}})$ **evaluable `empty`** frames without a `holding` interruption exceeding $N(t_{\text{flicker}})$ frames. `unknown` frames **never** increment the empty counter.
5. **`RETURNED_TO_HOLDING`** (Next-Chunk Early Stop): Inside the `chunk_{N+1}` lookahead window $[0, t_{\text{lookahead}}]$, the hand accumulates $N(t_{\text{return}})$ `holding` frames. Processing of `chunk_{N+1}` **stops immediately**.

#### Initial v1 Parameter Set (Calibration Starting Point)

| Parameter | Default (sec) | Frames @ 3 fps | Frames @ 6 fps | Rationale |
| :--- | :---: | :---: | :---: | :--- |
| `t_hold_confirm_sec` | `1.0 s` | 3 | 6 | Matches operator's ~7-frame example at 6 fps (1.17 s) and 3 fps (2.33 s) while rejecting 1–2 frame spikes. |
| `t_empty_confirm_sec` | `0.8 s` | 3 | 5 | Fast enough to confirm concealment near the end of an 8 s chunk while rejecting brief empty flicker. |
| `t_flicker_gap_sec` | `0.35 s` | 1 | 2 | Tolerates 1-frame flicker @ 3 fps or 2-frame flicker @ 6 fps without resetting a phase. |
| `t_lookahead_sec` | `1.5 s` | 5 | 9 | Generalizes the product's ~8-frame @ 6 fps (1.33 s) early-stop rule to both 3 fps and 6 fps. |
| `t_return_hold_sec` | `0.5 s` | 2 | 3 | Prevents a single noisy `holding` frame in `chunk_{N+1}` from falsely suppressing a real theft. |
| `t_min_evaluable_sec` | `1.0 s` | 3 | 6 | Minimum evaluable (`holding` or `empty`) duration required in the alarm chunk to emit a non-`indeterminate` verdict. |

> **Note on Subsampling:** Running HOI-DETR on all 48 frames of an 8 s chunk at 6 fps is acceptable for v1 (typical host GPU inference: ~0.8–2.0 s for 48 frames depending on batching and GPU). If latency budgets later require subsampling 6 fps chunks, subsample uniformly to **3 fps** (every 2nd frame) and pass `effective_fps = 3.0` to the temporal FSM—the second-based rules remain valid.

---

## 3. Next-Chunk Lookahead State Machine (§2.3 & §7.15)

`chunk_{N+1}` is **only** consulted when:
1. HAR v3 recorded a hand-to-body approach in `chunk_00N`, **AND**
2. At least one hand reached `CONFIRMED_HOLDING` in `chunk_00N` and ended the chunk in either `CONFIRMED_EMPTY` or `OCCLUDED_AFTER_HOLDING`.

If `chunk_{N+1}` is needed, the filter distinguishes three disk/session states via CLI flags (`--next-chunk-dir` and `--is-last-chunk`):

| Alarm Chunk End State | `chunk_{N+1}` Provided | `chunk_{N+1}` Missing & Session Active (`--is-last-chunk` = False) | `chunk_{N+1}` Missing & Session Ended (`--is-last-chunk` = True) |
| :--- | :--- | :--- | :--- |
| **`CONFIRMED_EMPTY`** | Scan `[0, t_lookahead_sec]`. If `RETURNED_TO_HOLDING` $\to$ **early stop**, `false_positive` (`holding_returns_next_chunk`). Else $\to$ `tentative_theft`. | Emit **provisional** `tentative_theft` (if conf $> 0.50$, else `indeterminate`) with `needs_next_chunk: true`. C3 re-invokes when `chunk_{N+1}` is ready. | Finalize as `tentative_theft` (`needs_next_chunk: false`), append `"next_chunk_unavailable_session_ended"` to `limitations`. |
| **`OCCLUDED_AFTER_HOLDING`** | Scan `[0, t_lookahead_sec]`. If `RETURNED_TO_HOLDING` $\to$ `false_positive` (`holding_returns_next_chunk`). If `CONFIRMED_EMPTY` $\to$ `tentative_theft`. If still `unknown` $\to$ `false_positive` (`wrists_not_visible`). | Emit `indeterminate` (`reason: "wrists_not_visible_awaiting_next_chunk"`, no `confidence`) with `needs_next_chunk: true`. | Finalize as `false_positive` (`reason: "wrists_not_visible"`, `needs_next_chunk: false`) per §2.6. |

---

## 4. Confidence Calibration Formula (§2.7)

All verdicts obey the product operating threshold:
- Emit `tentative_theft` iff $C_{\text{theft}} > 0.50$.
- Emit `false_positive` iff $C_{\text{fp}} > 0.50$.
- Otherwise emit `indeterminate` and **omit** the `confidence` key.

### Phase-Level Score Aggregation
To prevent single-frame outliers from skewing confidence, phase confidences use the **median** of frame-level HOI probabilities over the frames belonging to that confirmed phase:
- $c_{\text{hold}}(h) = \text{median}\{p_t \mid t \in \text{HoldingPhase}(h)\}$
- $c_{\text{empty}}(h) = \text{median}\{p_t \mid t \in \text{EmptyPhase}(h)\}$

### Verdict Confidence Formulas

1. **`tentative_theft` (per hand $h$):**
   $$C_{\text{theft}}(h) = \sqrt{c_{\text{hold}}(h) \cdot c_{\text{empty}}(h)}$$
   - *Calibration check:* If $c_{\text{hold}} = 0.90$ and $c_{\text{empty}} = 0.90$, then $C_{\text{theft}} = 0.90$. If either leg is weak (e.g., $0.90$ and $0.25$), $C_{\text{theft}} = 0.47 \le 0.50 \to \text{indeterminate}$.

2. **`false_positive` — `never_held` (per hand $h$):**
   $$C_{\text{fp}}(h) = \text{median}\{p_t \mid y_t = \text{empty}\}$$
   - *Calibration check:* Consistently empty hand at $0.90$ HOI confidence $\to C_{\text{fp}} = 0.90$.

3. **`false_positive` — `still_holding` (per hand $h$):**
   $$C_{\text{fp}}(h) = \text{median}\{p_t \mid t \in \text{HoldingTail}(h)\}$$
   - Where $\text{HoldingTail}(h)$ are the `holding` frames in the final $2.0\text{ s}$ of the alarm chunk (or all confirmed holding frames if shorter).

4. **`false_positive` — `holding_returns_next_chunk` (per hand $h$):**
   $$C_{\text{fp}}(h) = \text{median}\{p_t \mid t \in \text{NextChunkReturnPhase}(h)\}$$

5. **`false_positive` — `no_body_approach` (global):**
   $$C_{\text{fp}} = 0.95 \cdot r_{\text{pose}}$$
   - Where $r_{\text{pose}} \in [0, 1]$ is the fraction of alarm-chunk frames with valid primary-person pose keypoints in HAR v3. If $r_{\text{pose}} < 0.50$, $C_{\text{fp}} < 0.48 \to \text{indeterminate}$ (prevents missing poses from looking like a confident FP).

6. **`false_positive` — `wrists_not_visible` (per hand $h$):**
   $$C_{\text{fp}}(h) = 0.55 + 0.30 \cdot r_{\text{unknown\_tail}}(h)$$
   - Where $r_{\text{unknown\_tail}}(h)$ is the fraction of `unknown` frames after the holding phase. Capped at `0.85` because occlusion is weaker evidence than visibly observing an object.

---

## 5. Two-Hand Combination Rule (§6)

Hands are evaluated **independently** once HAR v3 confirms a body approach on *either* hand (§2.5):

1. **Global Health Gate:** If HOI failed, poses are missing, or *both* hands have $< N(t_{\text{min\_evaluable}})$ evaluable frames (and neither is in `OCCLUDED_AFTER_HOLDING`) $\to$ `indeterminate`.
2. **Global Body-Approach Gate:** If `har_v3_body_approach == False` $\to$ `false_positive` (`no_body_approach`) if $C_{\text{fp}} > 0.50$, else `indeterminate`.
3. **Any-Hand Tentative Theft:** If either hand yields `tentative_theft` with $C_{\text{theft}}(h) > 0.50$:
   - Verdict = `tentative_theft`
   - Confidence = $\max_{h \in \text{theft\_hands}} C_{\text{theft}}(h)$
   - `still_holding` on the other hand does **not** cancel this verdict.
   - If the body-approach hand differs from the theft hand, append `"independent_hand_approach_mismatch"` to `limitations`.
4. **Pending Lookahead:** Else if either hand requires `chunk_{N+1}` (`needs_next_chunk == True`):
   - Emit `indeterminate` (with `needs_next_chunk: true`).
5. **All-Evaluable-Hands False Positive:** Else if all evaluable hands (or occluded-after-holding hands at session end) satisfy a §3.1 FP condition:
   - Combined confidence = $\min_{h \in \text{fp\_hands}} C_{\text{fp}}(h)$ (strict/conservative: we only suppress an alarm if we are confident on *both* hands).
   - If combined confidence $> 0.50$ $\to$ `false_positive`; else `indeterminate`.
6. **Fallback:** `indeterminate`.

---

## 6. Complete Scenario Matrix (§7)

| # | Scenario | Verdict | Reason Enum | Next Chunk Read? | Confidence Basis | Notes / Limitations |
| :-: | :--- | :--- | :--- | :---: | :--- | :--- |
| **1** | Never any `holding`, wrists mostly visible (HAR approach or not) | `false_positive` | `never_held` (or `no_body_approach` if HAR=False) | No | $\min(c_{\text{empty}}(L), c_{\text{empty}}(R))$ | Approach alone does not create an object. |
| **2** | Holding the whole chunk (approach or not) | `false_positive` | `still_holding` (or `no_body_approach`) | No | $\min$ of holding-tail confidences | Carrying is not concealment. |
| **3** | Short holding prefix, then visible empty, **with** HAR v3 approach | `tentative_theft` | `holding_then_visible_empty` | Yes (if available) | $\sqrt{c_{\text{hold}} \cdot c_{\text{empty}}}$ | Provisional `needs_next_chunk: true` if `chunk_{N+1}` not ready. |
| **4** | Same as #3 **without** HAR v3 approach | `false_positive` | `no_body_approach` | No | $0.95 \cdot r_{\text{pose}}$ | Typical shelf return. |
| **5** | Holding, then person turns away for rest of chunk; no next chunk | `indeterminate` (if active) / `false_positive` (if session ended) | `wrists_not_visible_awaiting_next_chunk` / `wrists_not_visible` | Wanted | Omitted (active) / $0.55 + 0.30 r_{\text{unk}}$ (ended) | `needs_next_chunk: true` when session is still active. |
| **6** | Same as #5, next chunk shows **visible empty** in prefix | `tentative_theft` | `holding_then_visible_empty_next_chunk` | Yes | $\sqrt{c_{\text{hold}} \cdot c_{\text{empty\_next}}}$ | `unknown` bridge does not erase prior `holding`. |
| **7** | Same as #5, next chunk shows **holding** in prefix | `false_positive` | `holding_returns_next_chunk` | Yes (early stop) | $c_{\text{hold\_next}}$ | Stops scanning `chunk_{N+1}` as soon as `t_return_hold_sec` is met. |
| **8** | Approach on **left**, holding $\to$ empty on **right** only | `tentative_theft` | `holding_then_visible_empty` | Yes (if available) | $\sqrt{c_{\text{hold}}(R) \cdot c_{\text{empty}}(R)}$ | Adds `"independent_hand_approach_mismatch"` to `limitations`. |
| **9** | Both holding; right becomes visible empty, left stays holding, approach present | `tentative_theft` | `holding_then_visible_empty` | Yes (if available) | $\sqrt{c_{\text{hold}}(R) \cdot c_{\text{empty}}(R)}$ | Left `still_holding` does not cancel Right `tentative_theft`. |
| **10** | Short last chunk (1–2 s), cannot satisfy `t_hold + t_empty` | `indeterminate` | `insufficient_duration` | No | Omitted | Do not invent a theft on truncated chunks. |
| **11** | Same gesture at **3 fps** (24 f) vs **6 fps** (48 f) | Identical | Identical | Identical | Identical (~within $\pm 0.02$) | Guaranteed by second-based thresholds converted via `export_fps`. |
| **12** | Overlapping chunk boundaries | Per-chunk verdict | Normal | Normal | Normal | **Filter's job:** score each chunk deterministically. **C3's job:** deduplicate adjacent `tentative_theft` alarms within the overlap window. |
| **13** | Multiple people in frame | Primary track only, or `indeterminate` | Normal / `multi_person_ambiguous` | Normal | Normal | v1 runs HOI cropped/associated to HAR v3's primary person track. If primary track cannot be matched to HOI hands, emit `indeterminate`. |
| **14** | HOI crash / missing weights / timeout | `indeterminate` | `pipeline_error` | No | Omitted | Emit valid JSON with `"error": {...}` on `stdout`, log traceback to `stderr`, exit code `2`. |
| **15** | Next chunk missing (session ended vs not ready) | Finalized vs Provisional | See §3 | No | See §3 | Controlled explicitly via `--is-last-chunk` flag from C3. |

---

## 7. CLI Contract, Configuration & Output Schema (§5 & §9)

### Centralized Configuration (`FilterConfig`)

All parameters live in a single dataclass (loadable from JSON/YAML via `--config`):

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class FilterConfig:
    confidence_threshold: float = 0.50
    t_hold_confirm_sec: float = 1.0
    t_empty_confirm_sec: float = 0.8
    t_flicker_gap_sec: float = 0.35
    t_lookahead_sec: float = 1.5
    t_return_hold_sec: float = 0.5
    t_min_evaluable_sec: float = 1.0
    min_pose_coverage_ratio: float = 0.50
    hoi_timeout_sec: float = 30.0
```

### CLI Entry Point

Mirrors `har/har_v3_report.py` so C3 can invoke it identically:

```bash
python -m theft_filter.cli \
  --chunk-dir /path/to/session/chunk_003 \
  [--next-chunk-dir /path/to/session/chunk_004] \
  [--is-last-chunk] \
  [--config /path/to/filter_config.json]
```

- **`stdout`**: Exactly **one** JSON object.
- **`stderr`**: Structured diagnostic logs.
- **Exit codes**: `0` for all normal verdicts (including data-driven `indeterminate`); `2` for infrastructure/runtime failures (HOI crash, missing weights, invalid CLI args), still attempting to emit an `indeterminate` JSON with an `error` object.

### Stable JSON Output Schema

```json
{
  "schema_version": "1.0",
  "chunk_id": "chunk_003",
  "next_chunk_id": "chunk_004",
  "filter": "theft_candidate_hoi_har_v3",
  "verdict": "tentative_theft",
  "confidence": 0.89,
  "reason": "holding_then_visible_empty",
  "needs_next_chunk": false,
  "export_fps": 6.0,
  "har_v3_body_approach": true,
  "har_v3_approach_hands": ["left"],
  "hands": {
    "left": {
      "verdict": "false_positive",
      "reason": "never_held",
      "phases": [
        {"state": "empty", "start_sec": 0.0, "end_sec": 8.0, "confidence": 0.86}
      ],
      "holding_confidence": 0.0,
      "empty_confidence": 0.86
    },
    "right": {
      "verdict": "tentative_theft",
      "reason": "holding_then_visible_empty",
      "phases": [
        {"state": "holding", "start_sec": 0.5, "end_sec": 2.0, "confidence": 0.91},
        {"state": "empty", "start_sec": 2.5, "end_sec": 8.0, "confidence": 0.88}
      ],
      "holding_confidence": 0.91,
      "empty_confidence": 0.88
    }
  },
  "next_chunk_checked_sec": 1.5,
  "limitations": [
    "hoi_does_not_track_object_identity",
    "independent_hand_approach_mismatch"
  ],
  "error": null
}
```

#### Stable `reason` Enum Values
- **Tentative Theft:** `holding_then_visible_empty`, `holding_then_visible_empty_next_chunk`
- **False Positive:** `never_held`, `still_holding`, `holding_returns_next_chunk`, `no_body_approach`, `wrists_not_visible`
- **Indeterminate:** `low_confidence`, `insufficient_duration`, `insufficient_evaluable_frames`, `wrists_not_visible_awaiting_next_chunk`, `multi_person_ambiguous`, `pipeline_error`

*(When `verdict == "indeterminate"`, the `"confidence"` key MUST be omitted from the JSON payload.)*

---

## 8. Implementation Plan & Verification Strategy

### Module Layout

```text
theft_filter/
├── config.py          # FilterConfig dataclass + JSON loader
├── types.py           # Verdict, Reason enums, HandTimeline, FilterResult dataclasses
├── temporal_fsm.py    # Pure-Python FPS-invariant per-hand state machine (no GPU)
├── combiner.py        # Two-hand combine rule + confidence formulas
├── adapters/
│   ├── har_v3.py      # Wrapper around har/har_v3_report.py (reads/runs HAR v3)
│   └── hoi_detr.py    # Wrapper around object_detection/ analyze_session
├── cli.py             # C3 CLI entry point
└── tests/
    └── test_scenarios.py  # Synthetic unit tests (Scenarios 1–15, 3 fps & 6 fps)
```

### Synthetic Unit Test Plan (No GPU Required)
Implement deterministic unit tests in `tests/test_scenarios.py` by feeding synthetic `HandTimeline` objects directly into `temporal_fsm.py` and `combiner.py`:
1. **Scenarios 1–10**: Assert exact `verdict`, `reason`, `needs_next_chunk`, presence/absence of `confidence`, and `confidence > 0.50` bounds.
2. **Scenario 11 (FPS Invariance)**: Parameterize Scenarios 1–9 across `export_fps in [3.0, 6.0]` using wall-clock timeline generators and assert identical verdicts and reasons.
3. **Flicker & Occlusion Robustness**: Inject 1-frame `unknown` or `empty` glitches into `holding` phases and verify the FSM does not break.
4. **Early-Stop Verification**: Pass a mock `next_chunk` generator that raises an exception if iterated past `ceil(t_lookahead_sec * fps)` frames (or past `t_return_hold_sec` once holding returns) to prove early-stop is enforced.
5. **Calibration Dry Run**: Once deployed on a host with HOI-DETR weights, run on a labeled validation set (true hides, shelf-returns, never-held, still-carrying) to tune `t_hold_confirm_sec` and `t_empty_confirm_sec` before locking v1 defaults.