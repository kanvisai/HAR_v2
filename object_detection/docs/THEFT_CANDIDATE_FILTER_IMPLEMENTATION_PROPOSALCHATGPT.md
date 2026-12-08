# Theft-Candidate Filter: HOI-DETR + HAR v3

## Implementation proposal (v1)

**Status:** Proposed design for implementation and validation  
**Filter name:** `theft_candidate_hoi_har_v3`  
**Execution location:** Host process launched by orchestrator C3  
**Scope:** Reclassify an alarm already emitted by the existing theft model; do not detect theft independently.

---

## 1. Executive recommendation

Implement the filter as a deterministic, host-side pipeline with four stages:

1. Load and validate the alarm chunk, its manifest, the aligned frames, and the HAR v3 result.
2. Run HOI-DETR on **every exported frame** in the alarm chunk and normalize its output into timestamped, per-person, per-hand observations: `holding`, `empty`, or `unknown`, with a score and an evaluability reason.
3. Apply a **time-based short-run state machine** independently to the left and right hands. Require a sustained holding phase followed by a shorter, explicitly visible-empty phase. `unknown` must never be treated as `empty`.
4. If the alarm chunk provides a candidate transition, use only a bounded prefix of the immediately following chunk to veto it if reliable holding returns. Emit one JSON document for C3.

### Recommended temporal option: A — short frame runs, measured in seconds

Start with these parameters:

| Parameter | Initial value | Meaning |
|---|---:|---|
| `holding_confirm_s` | `1.00` | Minimum consecutive, evaluable holding duration to enter the carrying state |
| `empty_confirm_s` | `0.50` | Minimum consecutive, evaluable visible-empty duration after carrying to confirm the transition |
| `frame_min_confidence` | `0.50` | Minimum HOI class score for a frame to count as evaluable evidence |
| `min_never_held_coverage` | `0.70` | Minimum evaluable fraction of the alarm chunk, required per hand before claiming `never_held` |
| `min_never_held_evaluable_s` | `1.00` | Minimum evaluable duration per hand for a `never_held` decision |
| `next_return_onset_window_s` | `1.33` | Only a holding return that starts within this prefix of the next chunk can veto the candidate |
| `next_return_confirm_s` | `0.50` | Consecutive holding duration required to confirm a return; this can extend beyond the onset window |
| `verdict_threshold` | `0.50` | A final confidence must be **strictly greater than** this value |

Convert durations to frame slots using the manifest's `export_fps`, never a hard-coded 24- or 48-frame assumption:

- At 3 fps: holding requires `ceil(1.00 × 3) = 3` consecutive frame slots; visible empty requires `ceil(0.50 × 3) = 2` slots.
- At 6 fps: holding requires `6` slots; visible empty requires `3` slots.

A frame slot represents `1 / export_fps` seconds. Where reliable timestamps are available, use them to calculate elapsed time and detect gaps; otherwise use frame index divided by `export_fps`. A run is consecutive only when no missing-frame gap interrupts it. An `unknown` observation breaks a candidate run; it does not contribute to either run.

This option is preferable to the 2 s / 3 s retail practical trace because a 3 s empty confirmation is unnecessarily long for an 8 s concealment candidate. It is also more directly auditable than 1 Hz aggregation: it preserves frame-level ordering and visible-empty evidence while remaining time-stable across 3 fps and 6 fps.

**Do not implement object re-identification.** As required by the product decision, any reliably detected holding return in the next-chunk prefix vetoes the candidate, even though HOI-DETR cannot establish that it is the same physical object. Report this as a limitation in every applicable result.

---

## 2. Scope, fixed product rules, and implementation boundary

The theft model remains the trigger. C3 calls this filter only after a theft-model alarm. This filter must not rerun or rescore the theft model.

A `tentative_theft` means only that the evidence is consistent with **holding, then visibly empty, after a hand-to-body approach**. It does not identify a pocket, jacket, bag, cart, or other stash location, and it must not be called `confirmed_theft`.

The following are hard product rules:

- A valid HAR v3 hand-to-body approach in the alarm chunk is mandatory for `tentative_theft`.
- An approach by either hand satisfies the global approach gate. The HOI holding-to-empty transition is evaluated per hand and must occur on the same hand.
- The hand that approached the body does **not** have to be the hand with the holding-to-empty transition. This is the selected v1 product rule, although it can associate unrelated actions.
- A visibly empty hand is required. Occlusion, a back-facing person, blur, an unevaluable wrist, or HOI `unknown` is not empty.
- A reliable holding return in the next-chunk prefix produces `false_positive` and stops further next-chunk inference.
- The alarm chunk is the default analysis scope. Do not scan the whole session.
- Read `export_fps` from the chunk manifest. Support short final chunks without padding them to 8 seconds.
- HOI and HAR execute on the host. This proposal does not add Triton deployment or a new container image.

### Code-inspection boundary

The supplied material is a problem specification, not the referenced repository implementation. It names the current HAR v3 and HOI-DETR code, but does not include their source files or exact JSON contracts. Therefore this design specifies **adapters and normalized interfaces** rather than assuming undocumented function names, manifest keys, or HOI output fields. Before coding, inspect the existing HAR v3 CLI/report/export path and `object_detection/analyze_session` to map these interfaces onto the real code. Do not change HAR v3's existing JSON contract for other consumers.

---

## 3. Processing architecture

### 3.1 Stage 1 — load and validate the alarm chunk

C3 passes the alarm `chunk_00N/` directory. Load the same inputs that HAR v3 already consumes:

- `poses_full.npy`
- JPEGs under `frames/`
- `frames_meta.json`
- the chunk manifest, including `export_fps`
- session-parent files used by HAR v3, including `playback_poses.json` and `merged.npy`

Use the manifest and frame metadata to establish one canonical ordered timeline. Do not infer frame order from arbitrary directory listing order. Verify that each frame's image, metadata, and pose association is coherent. Preserve missing frame positions as unevaluable slots rather than silently compressing the timeline.

Validation requirements:

1. `export_fps` exists, is numeric, and is greater than zero. Missing or invalid fps is a structured input error; do not guess 3 or 6.
2. The alarm chunk has a valid identity and a usable frame timeline.
3. Frame timestamps are monotonic. If metadata timestamps are missing, use `frame_index / export_fps` and record that fallback in debug output.
4. Frame/pose alignment is checked using the same conventions as HAR v3. Missing pose data must not be converted into a negative approach result.
5. The final chunk's actual frame count and duration are retained. Do not synthesize missing frames to reach 24 or 48.

### 3.2 Stage 2 — resolve the person consistently

The HOI hands must refer to the **same person** that HAR v3 evaluated. If HAR v3 exposes a selected person/track, use that identity and associate HOI wrist/hand evidence with that person using the repository's existing pose/person mapping.

The v1 rule for multiple people is:

- If one person is selected consistently by HAR v3 and HOI can resolve that same person, process only that person.
- If HOI cannot associate its hand outputs with the HAR-selected person, or there are multiple plausible people and no reliable correspondence, return `indeterminate` with `reason: "ambiguous_person"`.
- Do not silently choose the largest person, first detection, or highest-confidence person unless that selection is already the shared HAR v3 convention.

This is deliberately conservative because the HOI testset described in the specification skips multi-person clips.

### 3.3 Stage 3 — evaluate HAR v3 approach

Consume the HAR v3 result for the **alarm chunk**. Distinguish three states:

- `approach`: HAR v3 completed successfully and reports a hand-to-body approach.
- `no_approach`: HAR v3 completed successfully and explicitly reports no approach.
- `unavailable`: output is missing, malformed, timed out, or failed.

`no_approach` is a deterministic veto: return `false_positive / no_body_approach`; it must never produce `tentative_theft`, even if HOI reports holding followed by empty. The filter may short-circuit HOI inference in this case, or run it only for diagnostics, because the required product gate has already failed.

`unavailable` is **not** equivalent to `no_approach`. Return `indeterminate` unless a deliberately enabled legacy fallback is used.

Legacy `har/pocket_filter/` is not a second detector requirement. Recommended v1 default: do not use it to create a positive verdict; if HAR v3 is missing, return `indeterminate / har_v3_unavailable`. If operational compatibility requires a legacy fallback, put it behind an explicit configuration flag, use it only when the v3 output is absent (never when v3 has a valid negative result), and set `har_approach_source: "legacy_fallback"` plus a limitation in the JSON. Do not require both HAR implementations.

### 3.4 Stage 4 — run HOI-DETR on all alarm-chunk frames

Run the existing HOI-DETR image pipeline on every exported JPEG in the alarm chunk. At the maximum described sampling rate this is approximately 48 frames; at the current rate it is approximately 24 frames for a typical 8 s chunk.

For each frame and each hand of the resolved person, normalize the HOI result to:

```json
{
  "timestamp_s": 1.5,
  "hand": "left",
  "label": "holding",
  "score": 0.91,
  "evaluable": true,
  "unknown_reason": null
}
```

Allowed labels are exactly `holding`, `empty`, and `unknown`. A record is evaluable only if:

- the wrist/hand belongs to the selected person;
- HOI has an unambiguous per-hand result;
- its label is `holding` or `empty`; and
- its class score meets `frame_min_confidence`.

Otherwise normalize it to `unknown` and preserve a reason such as `wrist_not_visible`, `person_ambiguous`, `blur`, `hoi_low_confidence`, `occluded`, or `hoi_error`.

**Confidence dependency:** the requested confidence field is only defensible if the adapter can obtain a per-frame HOI class score (or an equivalent score from the model's fused output). The specification names fused labels but does not define whether their scores are exposed. Inspect the actual HOI code. If it provides labels only, do not invent a probability such as `0.90` from the label alone. Either expose the underlying class score in a small adapter change or return `indeterminate` until a validated confidence proxy is agreed. Temporal agreement/coverage can be reported as debug metrics, but it is not automatically a calibrated model probability.

For v1, do not temporally subsample the alarm chunk. If runtime is too high, first use the existing model's safe batching/ROI path while still evaluating every exported time slot. Any future frame subsampling must be separately validated to preserve the 1.0 s holding and 0.5 s empty rules at both 3 fps and 6 fps; naive 1 Hz sampling does not preserve the short empty confirmation.

---

## 4. Per-hand temporal state machine

Run the state machine independently for `left` and `right`. Do not merge hands before temporal evaluation.

### 4.1 States

| State | Meaning |
|---|---|
| `NO_HOLD_CONFIRMED` | No sustained holding phase has been established yet |
| `HOLDING_CANDIDATE` | A consecutive holding run is accumulating but has not reached 1.0 s |
| `CARRYING` | At least 1.0 s of consecutive evaluable holding has been confirmed |
| `EMPTY_CANDIDATE` | A sustained carrying phase exists and consecutive visible-empty evidence is accumulating |
| `VISIBLE_EMPTY_CONFIRMED` | At least 0.5 s of consecutive evaluable empty evidence followed a confirmed carrying phase |
| `UNKNOWN_AFTER_HOLD` | Carrying was confirmed, but the latest observations are non-evaluable; no empty transition has been established |

### 4.2 Transition rules

1. **Enter carrying:** accumulate consecutive `holding` frame slots whose scores meet `frame_min_confidence`. Enter `CARRYING` when the accumulated duration reaches `holding_confirm_s`.
2. **Confirm visible empty:** after `CARRYING`, accumulate consecutive `empty` frame slots. Enter `VISIBLE_EMPTY_CONFIRMED` only when the accumulated duration reaches `empty_confirm_s`.
3. **Unknown is not empty:** an `unknown` frame breaks an in-progress holding or empty candidate run. After carrying has already been confirmed, unknown moves the state to `UNKNOWN_AFTER_HOLD`; the carrying history is retained, but no empty evidence is added.
4. **Holding during an empty candidate:** reset the empty candidate and return to `CARRYING`.
5. **Holding after visible-empty confirmation:** treat this as a new carrying episode (object identity is unknown). A later valid visible-empty run may create a new candidate transition. The chunk's final state, not an earlier transient empty phase, determines whether the hand ends visibly empty. If the chunk ends holding, it is `still_holding`; if it ends non-evaluable without a later empty confirmation, it is `wrists_not_visible` or pending lookahead.
6. **No backfilling:** never infer empty during an occluded interval, and never bridge a long/missing-frame gap as though observations were consecutive.

For regularly sampled frames, the corresponding minimum frame-slot counts are `ceil(holding_confirm_s × export_fps)` and `ceil(empty_confirm_s × export_fps)`. Use timestamps when available to avoid off-by-one errors and to detect gaps. A missing frame is a gap, not an `unknown` sample that can be skipped over while preserving a consecutive run.

### 4.3 Per-hand candidate qualification

A hand provides a valid transition only when all of the following hold:

- it entered `CARRYING` from a qualifying holding run;
- a later qualifying visible-empty run reached `empty_confirm_s`;
- the final reliable hand state in the alarm chunk is visibly empty (not a later confirmed holding state); and
- the HOI scores for both supporting phases are available.

The approach can be on the other hand. For example, a left-hand body approach plus a right-hand holding-to-visible-empty transition satisfies v1's product rule. This is a known association risk and must be surfaced in `limitations`.

### 4.4 `never_held` needs coverage, not just absence of a detection

Do not infer `never_held` merely because no holding label was emitted. For **each** hand, require:

- at least `min_never_held_evaluable_s` of evaluable observations;
- evaluable coverage of at least `min_never_held_coverage` of the alarm chunk's expected frame slots; and
- no qualifying holding run.

At least one valid visible-empty run should also be present for each hand. If one hand is mostly occluded, `never_held` cannot be established globally; return `indeterminate` unless another higher-priority deterministic reason applies (for example a valid HAR v3 `no_approach`).

This coverage gate prevents a mostly invisible hand from being classified as never holding an object.

---

## 5. Next-chunk lookahead state machine

### 5.1 When lookahead is needed

Only the immediately following chunk may be consulted, and only for the following unresolved alarm-chunk outcomes:

- a hand had a confirmed holding phase and then became visibly empty in the alarm chunk; or
- a hand had a confirmed holding phase but the alarm chunk ended non-evaluable, so a later visible-empty confirmation may still be possible.

Do not read later chunks or scan the session.

A hand that is still visibly holding at the end of the alarm chunk is `still_holding`; lookahead is not needed for that hand. If no hand ever had a qualifying holding phase and coverage is sufficient, classify `never_held`; lookahead is not needed.

### 5.2 Lookahead timing and early stop

Use two separate time parameters to avoid an ambiguous `max_frames` interpretation:

- `next_return_onset_window_s = 1.33`: the start of a reliable holding-return run must occur within the first approximately 1.33 s of the next chunk. At 6 fps this corresponds to approximately the first 8 frame slots; at 3 fps it scales to approximately 4 slots.
- `next_return_confirm_s = 0.50`: once such a run starts, require 0.50 s of consecutive, evaluable holding to confirm the return. Confirmation may extend beyond the onset window. Stop inference as soon as this return is confirmed.

This makes the supplied “around frame 8 at 6 fps” example a parameterized onset window, while avoiding a one-frame flicker veto. The maximum prefix normally needed is about 1.83 s (1.33 s onset window plus 0.50 s confirmation), not the whole next chunk. Record the actual frames/timestamps consumed. If product owners require a hard cap of exactly 1.33 s total rather than an onset window, that is a product trade-off: a return first appearing at the end of that prefix cannot also receive a 0.50 s confirmation within it.

A confirmed return on **either** hand is a veto: `false_positive / holding_returns_next_chunk`. Do not infer object identity; any confirmed holding return counts, as required by the product rule.

### 5.3 Use of next-chunk empty evidence

If the alarm chunk ended non-evaluable after a confirmed hold, a consecutive visible-empty run in the next chunk can complete the transition and support `tentative_theft`, provided HAR v3 approach is present and no reliable holding return is confirmed in the early-stop window.

If the alarm chunk already contained a complete holding-to-visible-empty transition, the next chunk is a **veto-only** check: the previous visible-empty evidence remains the evidence for the transition; the next chunk is not required to be empty. `unknown` in this veto-only prefix is not treated as empty and does not create positive evidence. It simply does not constitute a confirmed holding return. Report the next-chunk observability in debug fields so downstream reviewers can see when the veto check was weak.

### 5.4 Next-chunk availability states

C3 must pass enough session state to distinguish these cases:

| Status | Meaning | Filter behaviour |
|---|---|---|
| `ready` | Next chunk is present and complete enough to read | Process only the bounded prefix |
| `not_ready` | Session is still being written, or the next chunk is expected but not ready | Do not wait; return provisional `indeterminate`, set `needs_next_chunk: true`, and let C3 re-invoke |
| `session_ended` | Session is explicitly closed and no next chunk was recorded | No retry; decide from alarm-chunk evidence. If a confirmed hold was followed by no visible empty, use `false_positive / wrists_not_visible` |
| `missing_on_disk` | Session metadata says the next chunk exists, but its files are absent | Return `indeterminate` with a structured input/storage error; set `needs_next_chunk: true` only if C3 can retry after storage repair |
| `not_expected` | The caller explicitly says no lookahead is applicable | Decide from alarm chunk alone; document that no next-chunk veto was run |
| `invalid` | Next chunk exists but is malformed or has invalid manifest/timeline | Return `indeterminate` with a structured error; do not treat it as no holding return |

Do not infer `session_ended` solely from a missing directory. C3 must supply session-closed/expected-next-chunk information, ideally from the session manifest or orchestrator state. If that information is unavailable, classify the missing path as unresolved, not as a clean end-of-session.

### 5.5 Provisional result and C3 retry

When the next chunk is `not_ready` and lookahead is needed:

```json
{
  "verdict": "indeterminate",
  "reason": "next_chunk_not_ready",
  "needs_next_chunk": true,
  "provisional_verdict": "tentative_theft"
}
```

Do not include `confidence` for `indeterminate`. `provisional_verdict` is advisory only; C3 must leave the original theft-model alarm unchanged and must not treat it as a final positive or suppress it. Once `chunk_{N+1}` is ready, C3 re-invokes the same CLI for the same alarm chunk, passing the next chunk path and status `ready`. Use the same one-job-per-chunk-path orchestration pattern as HAR v3; do not block a worker waiting indefinitely for a future directory.

---

## 6. Confidence definition and verdict threshold

### 6.1 What the confidence means

Define `confidence` as the **strength of the evidence supporting this filter's policy verdict**, not as a calibrated probability that a real-world theft occurred. In particular, `false_positive / wrists_not_visible` means the filter has strong grounds to reject a concealment classification because the required visible-empty evidence was not obtained; it does not prove that the person did not steal.

Do not multiply frame probabilities across time. Consecutive frames are correlated, and a product would become artificially tiny. Use arithmetic means over the actual supporting run and use a conservative minimum when multiple necessary conditions must all hold.

### 6.2 Phase confidence

For a qualifying phase `P` (holding or visible-empty):

```text
phase_confidence(P) = arithmetic_mean(HOI class score for every frame slot
                                       in the qualifying consecutive run)
```

Use the model's score for the corresponding class, not the score of the competing class. Keep the run's first/last timestamp, frame count, duration, and score distribution in debug output. A phase score is only available when the HOI adapter exposes actual class scores.

For a hand with a valid holding-to-empty transition:

```text
hand_transition_confidence = min(holding_phase_confidence,
                                 visible_empty_phase_confidence)
```

The alarm's theft confidence is:

```text
theft_confidence = max(hand_transition_confidence for every qualifying hand)
```

HAR v3 is a mandatory Boolean gate. If it exposes a valid calibrated approach score, it may also be included in the minimum; if it exposes only a valid Boolean result, do not invent a probability for it. In that case the output should record `confidence_method: "hoi_phase_min; har_boolean_gate"`.

This produces approximately `0.90` when both the holding and empty supporting runs have approximately `0.90` HOI scores, matching the specification's intended interpretation.

### 6.3 False-positive confidence by reason

Use reason-specific support rather than a single arbitrary constant:

| FP reason | Confidence formula / requirement |
|---|---|
| `never_held` | Per hand, `min(empty_phase_confidence, evaluable_coverage_ratio)`. Global confidence is the **minimum** of the two per-hand values, because both hands must be sufficiently observed to support “never held.” Both hands must pass the coverage gates in §4.4. |
| `still_holding` | Minimum of the terminal qualifying holding-phase confidence and the evaluable coverage ratios needed to rule out a later visible-empty transition on the relevant hands. The final reliable state must be holding. |
| `holding_returns_next_chunk` | Minimum of the alarm-chunk holding-phase confidence and the confirmed next-chunk holding-return confidence. |
| `no_body_approach` | `1.0` only when HAR v3 completed successfully and explicitly returned `no_approach`. This is confidence in a deterministic policy gate, not a calibrated probability. If HAR supplies a trustworthy negative score, preserve it as a separate field. |
| `wrists_not_visible` | `1 - empty_confirmation_support`, where `empty_confirmation_support` is the strongest post-hold empty-run support normalized to `[0,1]` and capped at the required `empty_confirm_s`. This measures confidence that the required visible-empty confirmation was not obtained. If the result is `≤ 0.50`, emit `indeterminate` instead. |

For any FP candidate, apply the operating threshold strictly: emit `false_positive` only when its confidence is `> 0.50`. At exactly `0.50` or below, emit `indeterminate` and omit `confidence`.

### 6.4 Tentative-theft confidence

Emit `tentative_theft` only when:

1. HAR v3 successfully reports `approach` on the alarm chunk;
2. at least one hand passes the same-hand holding-to-visible-empty rule;
3. any required next-chunk check has completed without a confirmed holding return (or the session is explicitly ended); and
4. `theft_confidence > 0.50`.

Otherwise use `indeterminate`, except where a higher-priority FP rule applies.

### 6.5 Important calibration caveat

These formulas define a reproducible **evidence score**, not a statistically calibrated posterior. Before using the number as a business probability, evaluate it on labelled chunks and calibrate it (for example with held-out reliability curves). Until then, label it in documentation and dashboards as filter evidence confidence. Keep the strict `> 0.50` operating threshold fixed for the initial product test unless the product owner explicitly changes it.

---

## 7. Deterministic two-hand combination rule

Use the following order. It is deliberately explicit so that a persistent holding state on one hand does not cancel a valid transition on the other.

1. **Global hard failures:** malformed required input, missing/invalid poses, unavailable HAR v3 when needed, HOI failure when needed, or ambiguous person association → `indeterminate` with a specific error reason. A valid HAR v3 `no_approach` is the exception: it deterministically returns `false_positive / no_body_approach`.
2. **No body approach:** if HAR v3 is valid and reports no approach, return `false_positive / no_body_approach`. Do not emit tentative theft.
3. **Positive transition:** if either hand has a valid same-hand holding-to-visible-empty transition, the alarm is a tentative-theft candidate. If both hands qualify, use the **maximum** transition confidence. A `still_holding` state on the other hand does not cancel it. Apply the next-chunk veto before finalizing.
4. **Never held:** if neither hand has a qualifying holding phase and both hands pass the `never_held` coverage/evaluable-duration gates, return `false_positive / never_held` with the minimum two-hand support confidence.
5. **Still holding:** if there is no qualifying transition, all relevant hands are sufficiently evaluable, and a confirmed holding hand ends the chunk visibly holding, return `false_positive / still_holding`. Confidence must include sufficient coverage to rule out a later visible-empty phase.
6. **Wrists not visible:** if a hand had confirmed holding, but there is no later visible-empty confirmation and the relevant end-of-chunk/next-chunk evidence remains non-evaluable, return `false_positive / wrists_not_visible` only when the required decision window is complete (for example, the session ended or the next chunk was processed). If the next chunk is merely not ready, return provisional `indeterminate` and request re-invocation.
7. **Otherwise:** return `indeterminate / insufficient_evidence`.

A hand that is not evaluable must not be silently treated as an evaluable hand satisfying a false-positive condition. When the evidence does not support either a positive transition or a defensible FP reason, keep the original alarm by returning `indeterminate`.

---

## 8. Decision order / reference pseudocode

```text
load_and_validate_alarm_chunk()
if required_input_invalid:
    return indeterminate(input_error)

har = load_har_v3_result_for_alarm_chunk()
if har is valid and har.body_approach is false:
    return false_positive(no_body_approach, confidence=1.0)
if har is unavailable:
    return indeterminate(har_v3_unavailable)

person = resolve_same_person_as_har_v3()
if person is ambiguous:
    return indeterminate(ambiguous_person)

observations = run_hoi_on_all_alarm_frames(person)
if hoi_failed_or_required_scores_missing:
    return indeterminate(hoi_failed_or_scores_unavailable)

left  = evaluate_hand_timeline(observations.left, alarm_chunk)
right = evaluate_hand_timeline(observations.right, alarm_chunk)

candidates = valid_holding_then_visible_empty(left, right)
if candidates:
    if lookahead_is_required:
        if next_chunk_status == not_ready:
            return indeterminate(next_chunk_not_ready,
                                 needs_next_chunk=true,
                                 provisional_verdict=tentative_theft)
        if next_chunk_status == missing_on_disk or invalid:
            return indeterminate(next_chunk_unavailable)
        if next_chunk_status == ready:
            ret = inspect_next_prefix_for_holding_return()
            if ret.confirmed:
                return false_positive(holding_returns_next_chunk,
                                      confidence=min(original_hold_score,
                                                      ret.hold_score))
            # no confirmed return in the bounded prefix
        # session_ended / not_expected: no return is possible / requested
    c = max(candidate.transition_confidence for candidate in candidates)
    if c > 0.50:
        return tentative_theft(holding_then_visible_empty, confidence=c)
    return indeterminate(insufficient_confidence)

if both_hands_pass_never_held_gates:
    c = min(left.never_held_confidence, right.never_held_confidence)
    if c > 0.50:
        return false_positive(never_held, confidence=c)
    return indeterminate(insufficient_confidence)

if no_transition and all_relevant_hands_are_evaluable:
    if any_hand_ends_in_confirmed_holding:
        c = still_holding_support(left, right)
        if c > 0.50:
            return false_positive(still_holding, confidence=c)

if a_hand_had_confirmed_holding_but_never_confirmed_visible_empty:
    if required_next_chunk_is_not_ready:
        return indeterminate(next_chunk_not_ready, needs_next_chunk=true)
    if decision_window_is_complete:
        c = wrists_not_visible_support(left, right)
        if c > 0.50:
            return false_positive(wrists_not_visible, confidence=c)

return indeterminate(insufficient_evidence)
```

The implementation should keep the actual decision function pure (normalized inputs in, verdict object out). File access, inference, and C3 orchestration belong in adapters around it. This makes the temporal and combination rules unit-testable without a GPU.

---

## 9. Output JSON contract

### 9.1 Required top-level fields

| Field | Type | Notes |
|---|---|---|
| `chunk_id` | string | Alarm chunk identity |
| `filter` | string | Always `theft_candidate_hoi_har_v3` |
| `verdict` | enum | `false_positive`, `tentative_theft`, `indeterminate` |
| `reason` | enum | Stable machine-readable reason |
| `needs_next_chunk` | boolean | Whether C3 should re-invoke when the next chunk is ready |
| `next_chunk_status` | enum | `not_requested`, `ready`, `not_ready`, `session_ended`, `missing_on_disk`, `not_expected`, `invalid` |
| `export_fps` | number | Read from the chunk manifest |
| `har_v3_body_approach` | boolean or null | `null` when unavailable; never convert missing output to `false` |
| `har_approach_source` | string | `har_v3`, `legacy_fallback`, or `unavailable` |
| `hands` | object | Per-hand phases, scores, timing, and evaluability |
| `limitations` | string array | Include identity and independent-hand risks where relevant |

`confidence` is required for `false_positive` and `tentative_theft` and must be in `[0,1]`. It must be **absent**, not `null`, when `verdict` is `indeterminate`.

### 9.2 Recommended debug fields

Include:

- `confidence_method`
- `provisional_verdict` when an indeterminate result is waiting for lookahead
- `alarm_chunk_duration_s`, `alarm_frame_count`, and the timestamp source
- `next_chunk_frames_examined`, `next_chunk_examined_duration_s`, and `next_chunk_holding_return_detected`
- per-hand phase sequence and phase start/end times in seconds
- holding and empty phase scores, frame counts, and durations
- per-hand evaluable coverage ratio and non-evaluable reasons
- `temporal_parameters` used for this run
- structured `error` object for load/inference failures

These fields make the result comparable with the existing Tk HOI viewer and support threshold tuning without putting free-form diagnostic text in `reason`.

### 9.3 Example positive result

```json
{
  "chunk_id": "chunk_003",
  "filter": "theft_candidate_hoi_har_v3",
  "verdict": "tentative_theft",
  "confidence": 0.89,
  "confidence_method": "hoi_phase_min; har_boolean_gate",
  "reason": "holding_then_visible_empty",
  "needs_next_chunk": false,
  "next_chunk_status": "ready",
  "export_fps": 6,
  "har_v3_body_approach": true,
  "har_approach_source": "har_v3",
  "hands": {
    "left": {
      "phases": ["empty"],
      "holding_confidence": 0.0,
      "empty_confidence": 0.88,
      "evaluable_coverage": 0.92
    },
    "right": {
      "phases": ["holding", "empty"],
      "holding_confidence": 0.91,
      "empty_confidence": 0.89,
      "transition_confidence": 0.89,
      "holding_start_s": 0.5,
      "holding_end_s": 1.5,
      "empty_start_s": 1.7,
      "empty_end_s": 2.2,
      "evaluable_coverage": 0.96
    }
  },
  "next_chunk_frames_examined": 11,
  "next_chunk_examined_duration_s": 1.83,
  "next_chunk_holding_return_detected": false,
  "temporal_parameters": {
    "holding_confirm_s": 1.0,
    "empty_confirm_s": 0.5,
    "next_return_onset_window_s": 1.33,
    "next_return_confirm_s": 0.5,
    "frame_min_confidence": 0.5,
    "verdict_threshold": 0.5
  },
  "limitations": [
    "hoi_does_not_track_object_identity",
    "body_approach_hand_may_differ_from_transition_hand",
    "confidence_is_evidence_support_not_calibrated_theft_probability"
  ]
}
```

The example is illustrative; the actual frame count depends on timestamps, inclusive/exclusive frame indexing, and the manifest's fps.

### 9.4 Example provisional result

```json
{
  "chunk_id": "chunk_003",
  "filter": "theft_candidate_hoi_har_v3",
  "verdict": "indeterminate",
  "reason": "next_chunk_not_ready",
  "needs_next_chunk": true,
  "provisional_verdict": "tentative_theft",
  "next_chunk_status": "not_ready",
  "export_fps": 6,
  "har_v3_body_approach": true,
  "har_approach_source": "har_v3",
  "hands": {
    "left": {"phases": ["empty"], "evaluable_coverage": 0.91},
    "right": {
      "phases": ["holding", "empty"],
      "holding_confidence": 0.91,
      "empty_confidence": 0.89,
      "transition_confidence": 0.89
    }
  },
  "limitations": ["next_chunk_veto_pending"]
}
```

There is intentionally no `confidence` field on an `indeterminate` result.

### 9.5 Stable reason enum

Recommended `reason` values:

- `holding_then_visible_empty`
- `never_held`
- `still_holding`
- `holding_returns_next_chunk`
- `no_body_approach`
- `wrists_not_visible`
- `insufficient_evidence`
- `insufficient_confidence`
- `next_chunk_not_ready`
- `next_chunk_unavailable`
- `har_v3_unavailable`
- `pose_missing`
- `manifest_invalid`
- `frames_missing_or_misaligned`
- `hoi_failed`
- `hoi_scores_unavailable`
- `ambiguous_person`

Keep detail in separate fields; do not make `reason` a free-form sentence. `error.code` can carry lower-level implementation errors without expanding the verdict reason enum every time.

### 9.6 JSON Schema (proposed Draft 2020-12)

The following schema captures the verdict/confidence relationship and the minimum stable contract. Expand `hands` and debug properties as implementation fields are finalized.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://kanvis.invalid/schemas/theft-candidate-filter-v1.schema.json",
  "title": "Theft candidate HOI + HAR v3 result",
  "type": "object",
  "required": [
    "chunk_id", "filter", "verdict", "reason", "needs_next_chunk",
    "next_chunk_status", "export_fps", "har_v3_body_approach",
    "har_approach_source", "hands", "limitations"
  ],
  "properties": {
    "chunk_id": {"type": "string", "minLength": 1},
    "filter": {"const": "theft_candidate_hoi_har_v3"},
    "verdict": {"enum": ["false_positive", "tentative_theft", "indeterminate"]},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "reason": {
      "enum": [
        "holding_then_visible_empty", "never_held", "still_holding",
        "holding_returns_next_chunk", "no_body_approach", "wrists_not_visible",
        "insufficient_evidence", "insufficient_confidence", "next_chunk_not_ready",
        "next_chunk_unavailable", "har_v3_unavailable", "pose_missing",
        "manifest_invalid", "frames_missing_or_misaligned", "hoi_failed",
        "hoi_scores_unavailable", "ambiguous_person"
      ]
    },
    "needs_next_chunk": {"type": "boolean"},
    "provisional_verdict": {"enum": ["false_positive", "tentative_theft"]},
    "next_chunk_status": {
      "enum": ["not_requested", "ready", "not_ready", "session_ended", "missing_on_disk", "not_expected", "invalid"]
    },
    "export_fps": {"type": "number", "exclusiveMinimum": 0},
    "har_v3_body_approach": {"type": ["boolean", "null"]},
    "har_approach_source": {"enum": ["har_v3", "legacy_fallback", "unavailable"]},
    "confidence_method": {"type": "string"},
    "hands": {
      "type": "object",
      "required": ["left", "right"],
      "properties": {
        "left": {"$ref": "#/$defs/hand"},
        "right": {"$ref": "#/$defs/hand"}
      },
      "additionalProperties": false
    },
    "limitations": {"type": "array", "items": {"type": "string"}},
    "error": {
      "type": "object",
      "required": ["code", "message"],
      "properties": {
        "code": {"type": "string"},
        "message": {"type": "string"},
        "retryable": {"type": "boolean"}
      },
      "additionalProperties": true
    }
  },
  "$defs": {
    "hand": {
      "type": "object",
      "properties": {
        "phases": {"type": "array", "items": {"enum": ["holding", "empty", "unknown"]}},
        "holding_confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "empty_confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "transition_confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "evaluable_coverage": {"type": "number", "minimum": 0, "maximum": 1},
        "holding_start_s": {"type": "number", "minimum": 0},
        "holding_end_s": {"type": "number", "minimum": 0},
        "empty_start_s": {"type": "number", "minimum": 0},
        "empty_end_s": {"type": "number", "minimum": 0},
        "unknown_reasons": {"type": "array", "items": {"type": "string"}}
      },
      "additionalProperties": true
    }
  },
  "allOf": [
    {
      "if": {"properties": {"verdict": {"enum": ["false_positive", "tentative_theft"]}}},
      "then": {
        "required": ["confidence"],
        "properties": {"confidence": {"type": "number", "exclusiveMinimum": 0.5, "maximum": 1}}
      }
    },
    {
      "if": {"properties": {"verdict": {"const": "indeterminate"}}},
      "then": {"not": {"required": ["confidence"]}}
    }
  ],
  "additionalProperties": true
}
```

The example `$id` uses the reserved `.invalid` domain intentionally; replace it with the repository's actual schema URI if the schema is published. The schema requires a confidence greater than 0.50 for finalized non-indeterminate results, matching the strict product threshold.

---

## 10. CLI and C3 integration

### 10.1 Proposed CLI

Use a separate entry point rather than modifying the existing HAR v3 report contract:

```bash
python -m har.theft_candidate_filter \
  /path/to/chunk_003 \
  --next-chunk /path/to/chunk_004 \
  --next-chunk-status ready \
  --config /path/to/theft_candidate_filter.yaml
```

For a chunk whose successor is not yet ready:

```bash
python -m har.theft_candidate_filter \
  /path/to/chunk_003 \
  --next-chunk-status not_ready \
  --config /path/to/theft_candidate_filter.yaml
```

For a known final chunk:

```bash
python -m har.theft_candidate_filter \
  /path/to/chunk_003 \
  --next-chunk-status session_ended \
  --config /path/to/theft_candidate_filter.yaml
```

The exact module path is a proposal; align it with the repository's package layout after code inspection. C3 should pass the alarm chunk path, optional next-chunk path, and explicit successor status. Do not require the filter to infer session completion from filesystem timing.

### 10.2 Stdout, stderr, and exit codes

- **stdout:** exactly one JSON document, including structured error results.
- **stderr:** logs, timings, model diagnostics, and stack traces. Never print progress text or a second JSON object to stdout.
- Suggested exit codes:
  - `0`: a result was computed (including a valid `indeterminate` result).
  - `2`: provisional result is waiting for the next chunk (`needs_next_chunk: true`).
  - `10`: required input/manifest/pose/frame validation failure.
  - `20`: HOI model load or inference failure.

C3 must parse the JSON even when the process exits non-zero. Do not let an HOI crash look like a high-confidence FP. An alternative is always exit `0` with `error` fields, but a distinct non-zero code is preferable for operational monitoring; choose one contract and test it.

### 10.3 C3 action table

| Filter result | C3 action |
|---|---|
| `false_positive` with confidence `> 0.50` | Suppress or mark the theft-model alarm as FP |
| `tentative_theft` with confidence `> 0.50` | Keep as tentative concealment; do not claim stash location |
| `indeterminate` | Leave the alarm as the theft model left it |
| `needs_next_chunk: true` | Leave the alarm unchanged and schedule/re-invoke for the same alarm chunk when `chunk_{N+1}` is ready |
| Process/input/HOI error | Leave the alarm unchanged; log the structured failure and retry only according to C3's retry policy |

C3 owns persistence, event lifecycle, and duplicate alarm suppression. The filter returns evidence for one alarm chunk; it must not mutate the source chunks.

### 10.4 Overlapping chunk boundaries and duplicate alarms

HAR v3 already warns about overlap. The filter should report the alarm chunk identity and the time interval/frame timestamps used, but should not attempt session-wide event deduplication.

C3 must ensure that the same physical hide is not counted twice when adjacent/overlapping chunks independently trigger the theft model. Use the theft model's stable event/alarm identifier if available; otherwise deduplicate by session identity plus overlapping alarm-time interval (with a tolerance based on the configured chunk overlap). Keep the filter's verdict attached to the canonical alarm event. This is a C3 responsibility, not a reason to scan earlier/later chunks inside this filter.

---

## 11. Scenario matrix

The following table covers all scenarios in the input specification. “Next chunk?” means whether the filter reads it for this alarm; a next chunk that is not ready produces a pending result rather than a blocking wait.

| # | Scenario | Verdict / reason | Read next chunk? | Confidence basis |
|---:|---|---|---|---|
| 1 | No reliable holding on either hand; wrists mostly visible; HAR approach may be present or absent | `false_positive / never_held` when both hands pass coverage gates; otherwise `indeterminate / insufficient_evidence` | No | Minimum of left/right `min(empty phase score, coverage ratio)` |
| 2 | Holding throughout the chunk; no later visible-empty confirmation | `false_positive / still_holding` if terminal holding is visible and relevant coverage is sufficient | No | Minimum of terminal holding score and coverage support |
| 3 | Short holding prefix, then visible empty, with HAR v3 approach | `tentative_theft / holding_then_visible_empty`, subject to next-chunk veto | Yes, if successor is expected/available | Minimum of holding and empty phase scores; max across qualifying hands |
| 4 | Same transition but no HAR v3 approach | `false_positive / no_body_approach` | No | Valid HAR v3 negative gate (`1.0` policy-gate confidence unless a negative score is available) |
| 5 | Holding, then person turns away; no next chunk / session has ended | `false_positive / wrists_not_visible` | No; session end is known | Confidence that required visible-empty support was not obtained; if `≤0.50`, use `indeterminate` |
| 6 | Same as 5, next chunk shows visible empty and no confirmed holding return | `tentative_theft / holding_then_visible_empty` | Yes | Minimum of alarm holding and next-chunk empty scores; apply next-return veto |
| 7 | Same as 5, next chunk shows a confirmed holding return inside the onset window | `false_positive / holding_returns_next_chunk` | Yes; stop as soon as return is confirmed | Minimum of prior holding score and next return holding score |
| 8 | Approach on left, holding-to-empty transition on right | `tentative_theft / holding_then_visible_empty` | Yes, if required | Right-hand transition confidence; include `body_approach_hand_may_differ_from_transition_hand` limitation |
| 9 | Both hands hold; right becomes visibly empty; left remains holding; approach exists | `tentative_theft / holding_then_visible_empty` based on right hand | Yes, if required | Right-hand transition confidence; left `still_holding` does not cancel it |
| 10 | Short final chunk cannot complete the configured temporal/coverage windows (for example 1 s) | `indeterminate / insufficient_evidence` | No, unless it has an unresolved post-hold state and a successor is expected | No confidence field; a truncated timeline cannot satisfy missing duration by assumption |
| 11 | Same gesture exported at 3 fps and 6 fps | Same verdict when timestamps represent the same underlying evidence | Same policy | Time thresholds scale through `export_fps`; compare normalized phase durations, not fixed frame counts |
| 12 | Overlapping chunk boundaries cause the same hide to appear in two alarms | Per-alarm verdict may be valid in both chunks; C3 deduplicates the physical event | No session-wide scan | Filter reports its interval; C3 uses stable event ID or overlapping time intervals |
| 13 | Multiple people in the frame and no reliable HAR/HOI person match | `indeterminate / ambiguous_person` | No | No valid per-person evidence score |
| 14 | HOI crashes or weights are missing | `indeterminate / hoi_failed` (structured error; non-zero process exit recommended) | No | No confidence; never substitute a confident FP |
| 15a | Next chunk absent because it is not ready yet | `indeterminate / next_chunk_not_ready`, `needs_next_chunk: true`; optional `provisional_verdict` | No wait; C3 re-invokes later | No confidence until the required veto check completes |
| 15b | Next chunk absent because the session ended | Decide from alarm chunk; for held-then-occluded with no visible empty, `false_positive / wrists_not_visible` | No | Reason-specific FP evidence confidence; no retry |
| 15c | Session metadata says next chunk exists but it is missing on disk | `indeterminate / next_chunk_unavailable` with storage error | No; retry only if C3 can restore/re-read it | No confidence; missing storage is not “no holding return” |

---

## 12. Unit-test plan (no GPU)

Build the pure temporal evaluator around synthetic observations. Each test should specify `export_fps`, per-frame timestamps, per-hand labels/scores, HAR v3 approach, next-chunk status, and expected verdict/reason. Run each relevant timeline at both 3 fps and 6 fps.

Minimum test groups:

1. `never_held`: both hands visible/empty with sufficient coverage; insufficient coverage on one hand; one hand fully unknown.
2. `still_holding`: one hand holds through the chunk; both hands hold; final state unknown after a hold.
3. Valid holding-to-empty: minimum-duration runs at 3 fps and 6 fps; one frame short of holding threshold; one frame short of empty threshold; unknown inserted into the empty run.
4. HAR gate: transition plus `approach`; transition plus `no_approach`; missing/invalid HAR result.
5. Independent hands: left approach/right transition; left still holding/right transition; both transitions (assert max confidence).
6. Lookahead veto: holding return begins inside the onset window and reaches the confirmation duration; a single-frame flicker does not veto; holding begins outside the onset window; no holding return; unknown-only prefix.
7. Turn-away exception: alarm chunk has holding then unknown; next chunk has visible empty; next chunk has holding return; next chunk is not ready; session has ended.
8. Short final chunks: durations below the needed phase/coverage thresholds remain indeterminate.
9. Timing: identical gestures at 3 fps and 6 fps yield the same state transitions; irregular timestamps and missing-frame gaps break consecutive runs.
10. Multi-person association: resolvable primary track; ambiguous track mapping returns `indeterminate`.
11. Operational errors: missing fps, missing frames, malformed metadata, missing weights, HOI exception, and next chunk missing on disk.
12. Schema/CLI: validate each output against the JSON Schema; assert no `confidence` key exists for any `indeterminate`; assert stdout contains exactly one JSON document.

For threshold boundaries, include exact cases: confidence `0.50` must be `indeterminate`; `0.5001` may pass if all other rules pass. Also test that `unknown` never increments empty duration and that a holding return causes early termination once the confirmation rule is satisfied.

---

## 13. Initial labelled-chunk validation plan

Before enabling suppression in production, run a small labelled validation set containing at least:

- true hides (including fast transitions and back-facing/occluded endings);
- shelf returns (holding followed by empty without HAR v3 approach);
- `never_held` alarms;
- still-carrying alarms;
- next-chunk object/holding returns;
- multi-person and poor-visibility examples;
- short final chunks.

For each example, record the expected human label, filter verdict, reason, raw HOI phase timeline, HAR v3 result, next-chunk status, confidence, and frames consumed. Compare the Tk HOI viewer's `practical_trace` with the proposed state machine for debugging, but do not let the 2 s / 3 s practical-trace thresholds silently override the chosen 1.0 s / 0.5 s v1 rule.

Tune only the explicitly configured parameters. In particular, check whether 1.0 s holding and 0.5 s visible empty separate shelf returns from hides without creating too many flicker transitions. Report precision/recall by scenario class and by export rate. Calibrate confidence only on held-out labelled data; do not tune the final `0.50` threshold and the temporal parameters simultaneously on the same small sample.

### Runtime measurement

The spec says 24/48 HOI frames per typical 8 s chunk are acceptable, but no hardware, model latency, or batch size is supplied. Therefore do not promise a numeric runtime. Measure wall-clock inference and total filter time separately at 3 fps and 6 fps, and report p50/p95 over representative chunks. Log model initialization separately from per-chunk inference. Prefer batching if the existing HOI pipeline supports it without changing predictions.

A real-chunk dry run should be documented only when both the model weights and a representative chunk are available. If they are not available, explicitly state: **“GPU HOI inference was not run; validation used synthetic timelines only.”**

---

## 14. Single configuration block

Keep temporal and confidence thresholds in one config file; do not scatter constants across the implementation.

```yaml
filter_name: theft_candidate_hoi_har_v3

sampling:
  fps_source: chunk_manifest.export_fps
  process_every_exported_frame: true
  allow_temporal_subsampling: false
  frame_min_confidence: 0.50

alarm_temporal:
  holding_confirm_s: 1.00
  empty_confirm_s: 0.50
  min_never_held_coverage: 0.70
  min_never_held_evaluable_s: 1.00

next_chunk:
  return_onset_window_s: 1.33
  return_confirm_s: 0.50
  read_only_immediate_successor: true
  pending_when_not_ready: true

verdict:
  confidence_threshold: 0.50
  comparison: strictly_greater_than
  indeterminate_has_confidence: false

hoi:
  require_per_frame_class_scores: true
  unknown_is_empty: false
  unknown_breaks_candidate_runs: true
  object_reidentification: false

people:
  require_same_person_as_har_v3: true
  ambiguous_person_policy: indeterminate

har:
  required: true
  legacy_fallback_enabled: false

runtime:
  process_alarm_chunk_only: true
  max_next_chunk_scope_s: 1.83  # onset window + return confirmation; stop early on confirmed return
```

If the code interprets the manifest/timestamp durations differently, preserve the semantic seconds and document the conversion; do not change the thresholds to fixed frame counts.

---

## 15. Risks and explicit limitations

1. **No object identity:** a different object being picked up in the next chunk is indistinguishable from the original object returning. The required product rule still treats any confirmed holding return as `false_positive`. Include `hoi_does_not_track_object_identity` in the output.
2. **Independent hands:** the body approach can be on one hand while the holding-to-empty transition is on the other. This is a deliberate v1 choice and can associate unrelated actions. Include `body_approach_hand_may_differ_from_transition_hand` in the output.
3. **Visibility limits:** visible-empty evidence is required for a positive verdict. The filter may reject a real concealment when the person turns away or the wrist is occluded. This is intentional for v1; do not reinterpret unknown as empty to improve recall.
4. **Confidence is not calibrated by design alone:** the formula makes evidence aggregation reproducible, but a score of 0.90 is not a 90% real-world theft probability until calibrated on labelled data.
5. **Multi-person limitation:** if HOI cannot reliably follow HAR v3's selected person, return indeterminate. Do not guess.
6. **Chunk overlap:** the filter is per alarm; C3 must deduplicate duplicate alarm events across overlapping chunks.
7. **Next-chunk readiness:** C3 must distinguish a not-yet-written chunk, a final session boundary, and a missing-on-disk chunk. Filesystem absence alone is insufficient to identify session end.
8. **HOI output contract:** the actual repository may expose only fused labels rather than per-frame class scores or may aggregate over a clip. The implementation must inspect and, if necessary, adapt the HOI pipeline so frame ordering, per-hand labels, scores, and unknown reasons remain available. Do not fabricate unavailable scores.

---

## 16. Delivery checklist

- [ ] Inspect HAR v3 C3 integration and preserve its existing input/output conventions.
- [ ] Inspect `object_detection/analyze_session` and expose normalized per-frame, per-hand HOI labels, scores, timestamps, and unknown reasons.
- [ ] Implement a pure, GPU-free per-hand temporal evaluator using the configured seconds-based thresholds.
- [ ] Implement deterministic two-hand combination and reason-specific confidence formulas.
- [ ] Implement bounded next-chunk lookahead, early stop, and explicit successor-status handling.
- [ ] Add CLI entry point and JSON Schema; keep stdout to one JSON document.
- [ ] Add synthetic unit tests for scenarios 1–11 and operational/error cases.
- [ ] Add C3 re-invocation for `needs_next_chunk: true` and C3-level overlap deduplication.
- [ ] Run labelled-chunk validation at both 3 fps and 6 fps; record p50/p95 runtime.
- [ ] Run a real-chunk GPU dry run only if weights and sample data are available; otherwise state that it was not run.
- [ ] Keep all thresholds in the single configuration block above.

**Final v1 decision:** use Option A (1.00 s consecutive holding, then 0.50 s consecutive visible empty), keep HAR v3 approach as a mandatory alarm-chunk gate, score hands independently, use the next chunk only as a bounded return veto or to resolve a post-hold occlusion, and return `indeterminate` whenever required evidence or input validity is missing. This is the safest implementation consistent with the product rules: it avoids treating occlusion as empty, avoids scanning the session, and keeps the filter's positive label explicitly tentative.
