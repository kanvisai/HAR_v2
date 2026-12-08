# Theft-Candidate Filter (HOI-DETR + HAR v3) — Consolidated Design Proposal

**Filter id:** `theft_candidate_hoi_har_v3` · **Design version:** 1.1 · **Status:** ready for implementation (after the Step-0 repository inspection in §4)
**Inputs reviewed:** `THEFT_CANDIDATE_FILTER_HOI_HAR_SPEC.md` (the spec), plus the Gemini, Grok and ChatGPT proposals.
**Audience:** the implementation agent and the C3 owner.

**Changes in 1.1** (after review by the implementation agent):
- An `empty` with the hand at the body now **counts as release evidence** (1.0 required the hand to be off the body, which pushed real pocket hides into `wrists_not_visible`). The release zone is reported instead (§6.3).
- A return in the next-chunk window **vetoes only the hand that returned**; a transition on the other hand stands (§9.3).
- Policy reasons (`wrists_not_visible`, `approach_not_linked_to_transition`) are set to **0.50 in v1**: `indeterminate`, alarm kept, reason still logged, until shadow-mode data justifies suppression (§12).

---

## 0. TL;DR — the decisions

1. **Temporal rule: Option A, made robust ("A+").** Per hand, the filter uses duration-based phases in seconds. A 1-frame flicker becomes `unknown` instead of switching to the opposite label. Short `unknown` gaps are bridged inside a phase and never count as evidence. A hand needs **≥ 1.00 s of holding evidence**, then **≥ 0.67 s of visible-empty evidence**. Options B, C and D are rejected as primary rules; D is kept only as the *scope* of the lookahead (alarm chunk plus a bounded prefix of the next chunk).
2. **All default durations sit on a 1/3 s grid** (0.67, 1.00, 1.33, 2.67 s). Both 3 fps and 6 fps then give *exactly* the same effective durations. This is what makes scenario 11 hold by construction. None of the three proposals got this fully right (§1).
3. **An `empty` with the hand at the body counts as release evidence.** It is exactly what HOI shows while an item goes into a pocket. Each frame records whether the hand was at the body, and the release is reported as `off_body`, `at_body` or `mixed` for the later stash-location filter. A hand that enters a pocket and comes back out holding is caught by the return veto, not by discarding the evidence.
4. **HAR v3 has three states: `approach`, `no_approach` and `unavailable`.** Missing HAR output is never treated as "no approach". A `no_approach` result is scaled by how well the wrists were observed. When HAR v3 exposes event times, the approach must be **causally linked** to the transition: it cannot end before the hold started.
5. **Hands are scored independently**, as the product requires. Two guards that none of the proposals had: a **hand-to-hand transfer / left-right swap guard**, and a **never-held guard against an unobserved chunk start**. Without it, an object picked up in the previous chunk could be hidden off-camera and labelled `never_held`.
6. **Lookahead is a merged timeline**: the alarm chunk plus a time-bounded prefix of `chunk_{N+1}`, deduplicated by timestamp because chunks can overlap. Lookahead runs only for hands that held and ended *not holding*. A confirmed return vetoes **that hand's** transition only; the scan stops early once every such hand is decided. The spec's "frame 8 at 6 fps" maps exactly onto a **1.33 s onset window** (frame 4 at 3 fps).
7. **Confidence = evidence strength in [0, 1], not a calibrated probability.** For a theft: `min(c_hold, c_empty)`, then the max over hands. For an FP: a reason-specific formula, then the min over hands. Policy-driven reasons (`wrists_not_visible`, an unlinked approach) get **named policy constants**. In v1 both are 0.50, so they yield `indeterminate` (alarm kept, reason logged) until shadow-mode data justifies suppression; raising a constant above 0.50 turns suppression on.
8. **Provisional results are explicit.** When the verdict depends on the next chunk, the output carries `final: false` and `needs_next_chunk: true`. C3 acts only on `final: true`.
9. **Exit code 0 for every computed result**, including `indeterminate` and provisional ones. Non-zero codes are for input or inference failures only, and stdout always carries exactly one JSON document.
10. **Rollout in shadow mode first**, next to today's HAR-v3-only filter. The key KPIs are true-theft suppression (it must be near zero) and the **decision rate** (the share of alarms that are not `indeterminate`).

---

## 1. Review of the three proposals

### 1.1 Summary judgement

| | Gemini | Grok | ChatGPT |
|---|---|---|---|
| Overall rigor | Medium-high | Low-medium | **High** |
| Temporal rule | Option D + hysteresis FSM with flicker tolerance (good idea) | Option A, strict consecutive runs + per-frame confidence floor | Option A, strict consecutive runs, `unknown` breaks runs |
| FPS invariance | **Broken**: 0.8 s → 3 frames (1.0 s) at 3 fps vs 5 frames (0.83 s) at 6 fps. Its table says 0.35 s → 1 frame at 3 fps, but its own `ceil` formula gives 2 | Works by luck (0.7 s rounds to 0.67 s at both rates) | **Broken**: 0.5 s → 2 frames (0.67 s) at 3 fps vs 3 frames (0.50 s) at 6 fps |
| HAR missing vs negative | Not separated | Not separated | **Separated** (adopted) |
| `never_held` coverage gate | No | No (a mostly occluded hand becomes `never_held`) | **Yes** (adopted, extended) |
| Next-chunk statuses | `--is-last-chunk` flag (good) | Coarse | **Full status enum** (adopted, simplified) |
| Return veto | Per-hand count over a lookahead window | "First reliable holding" | Onset window + confirmation (good), but "a return on **either** hand vetoes" **breaks scenario 9**: the left hand is still holding in the next chunk |
| `wrists_not_visible` confidence | `0.55 + 0.30·r_unknown`: **inverted**, more occlusion means more confident suppression | Constant 0.70 | `1 − empty_support` ≈ 1.0, overstated |
| Theft confidence | Geometric mean of phase medians | `min × 0.95` (arbitrary factor) | `min` of phase means (adopted) |
| Internal consistency | §3 emits a provisional `tentative_theft`, but the §5 combiner emits `indeterminate` for the same case | Phase algorithm takes the "first holding run, then a later empty run", so hold → empty → hold could be scored as theft | Consistent |
| Exit codes | 0 / 2 | Non-zero on failure | Uses 2 for "provisional", which **collides with argparse's usage-error code**, and a provisional result is a normal outcome anyway |
| Runtime claims | **Invents** 0.8–2.0 s for 48 frames | — | Correctly refuses to promise numbers |

### 1.2 Ideas adopted

- **ChatGPT:** HAR `unavailable ≠ no_approach`; coverage gates before `never_held`; a separate onset window and confirmation for the return veto; an explicit next-chunk status passed by C3, with session end never inferred from a missing directory; confidence framed as evidence; no invented scores when HOI exposes none; a conditional JSON Schema (`confidence` absent iff `indeterminate`); a pure decision core with adapters around it.
- **Gemini:** flicker tolerance that does not reset a phase; an explicit "occluded after holding" state; `no_body_approach` confidence scaled by pose coverage; mixing the next-chunk prefix into the same timeline (Option D as scope).
- **Grok:** a per-frame minimum-confidence floor; a parameter-sweep table for calibration.

### 1.3 Problems none of the three addressed (new in this design)

1. **Where the hand was when the object disappeared.** Each empty frame records whether the hand was at the body (pocket, jacket, torso) or away from it. Both count as release evidence, and the zone is reported for the later stash-location filter (§6.3).
2. **Left/right swaps and hand-to-hand transfers** create a fake holding → empty on one hand at the same instant the other hand gains an object (§11.1).
3. **Approach before the object existed.** Someone scratches their belly, then later picks up an item and puts it back on the shelf: the approach passes the gate but cannot be concealment (§10.3).
4. **An unobserved chunk start** (the object was picked up in `chunk_{N-1}`) can turn a real hide into `never_held` (§8.2).
5. **Overlapping chunks.** The next chunk's first frames can duplicate the alarm chunk's last frames, so the lookahead window must be measured from the alarm chunk's end time, with deduplication by timestamp (§5.2).
6. **Raw per-frame labels vs `practical_trace`.** The filter must consume HOI per-frame fused labels, not the 2 s / 3 s trace-smoothed states, or Option B sneaks back in (§6.1).
7. **What "empty confidence" means for a detector.** A detector scores presence; absence needs a defined score (§6.2).
8. **Model-load cost on re-invocation.** HOI results are cached per chunk, so a `needs_next_chunk` re-run only infers the next-chunk prefix (§16.5).
9. **Decision rate as a KPI.** With 1280×720 frames and people about 3 m away, hands are small and `unknown` will be frequent. A filter that is almost always `indeterminate` is safe but useless, so this must be measured (§19).

---

## 2. Problem restatement and interpretation choices

The theft model has fired on an alarm chunk. The filter reclassifies the alarm as:

- `tentative_theft`: an HAR v3 hand-to-body approach in the alarm chunk, **and** some hand had a reliable holding phase that ended in a **visibly empty** hand, with no return of holding inside the veto horizon.
- `false_positive`: one of the reasons in the spec's §3.1, plus three refinements of them (§13).
- `indeterminate`: anything else. C3 leaves the alarm as the theft model left it.

The spec leaves some points open or slightly contradictory. These are the readings this design takes, each with a config switch where it matters:

| Point | Reading in this design | Config |
|---|---|---|
| §2.6 vs §3.3: no hand is ever visible | `wrists_not_visible` requires a **confirmed hold first** (spec §3.1.5: "after the point where we would need to see an empty hand"). A chunk with no evaluable evidence at all is `indeterminate / insufficient_evidence` | `fully_occluded_policy: indeterminate` |
| Scenario 14 (HOI crash) vs §2.4 (no approach is FP) | Spec-literal default: `indeterminate`. The option `har_only_fallback` reproduces today's HAR-v3-only behaviour when HOI is down | `on_hoi_failure: indeterminate` |
| Scenarios 1/2: reason when HAR is negative | An HOI-decisive reason (`never_held` / `still_holding`) wins over `no_body_approach`. All supporting reasons are listed in `supporting_fp_reasons` | fixed |
| "A hand visibly holding **again**" in the next chunk (§2.9) | Only hands that **held in the alarm chunk and ended it not holding** can produce a return. A hand still holding at the alarm's end is not "again" (this keeps scenario 9 correct). A hand that never held and picks up an item is a new pickup, not a return. A return vetoes **that hand's** transition only; a transition on the other hand stands | `return_veto_scope: hand` |
| §2.6: `wrists_not_visible` is an FP | The reason is kept, but in v1 its policy confidence is 0.50, so the verdict is `indeterminate` (alarm kept) until shadow data supports suppression. Needs product sign-off | `policy_confidence.wrists_not_visible: 0.50` |
| Return inside the alarm chunk after a confirmed release | Also a return, so FP. This is the consistent extension of the next-chunk rule: an in-chunk return is closer in time than the next-chunk prefix | fixed |
| A hand that is unresolved while the other hand is FP | Blocks the FP (`indeterminate`); an unobserved hand might be the concealing one | `unresolved_hand_blocks_fp: true` |

---

## 3. Architecture

```text
C3 ──► cli.py (one process per alarm chunk; prints exactly one JSON on stdout)
        │
        ├─ io/chunk.py       load manifest, export_fps, frames_meta timestamps, poses; build timeline
        ├─ adapters/har.py   read existing HAR v3 JSON (or invoke HAR v3 in-process) → HarResult
        ├─ adapters/person.py resolve the HAR v3 primary person; wrist tracks; left/right consistency
        ├─ adapters/hoi.py   HOI-DETR per frame and hand → FrameObs (cached), incremental for lookahead
        │
        └─ core/ (pure, no I/O, no GPU — fully unit-testable)
             frames.py      frame gating → label ∈ {H, E, U} + evidence e ∈ [0,1]
             segments.py    despeckle → bridge → segments → confirmed phases
             hand.py        per-hand outcome classification
             lookahead.py   merged-timeline lookahead state machine, early stop
             guards.py      transfer / L-R swap guard, approach causal link
             confidence.py  all confidence formulas
             combine.py     two-hand combination and final verdict
             result.py      JSON assembly (schema-validated in tests)
```

**Hard rule:** `core.decide(inputs: FilterInputs, cfg: FilterConfig) -> FilterResult` is deterministic and pure. File access, inference, caching and HAR invocation live only in adapters.

---

## 4. Step 0 — repository inspection, before writing code

The spec names the code but not its contracts. The implementation agent must check the items below and record the answers in `theft_filter/INTEGRATION_NOTES.md`. Each answer selects a branch already defined in this design.

| # | Check | If yes | If no |
|---|---|---|---|
| 1 | Where `export_fps` lives (chunk manifest vs `frames_meta.json`) and its key | Use it | Input error `manifest_invalid`; never assume 3 or 6 |
| 2 | `frames_meta.json` has per-frame **session-relative timestamps** | Use them (needed for overlap dedupe) | Fall back to `index / export_fps`; add limitation `timestamps_from_index`; assume no overlap unless the chunk config says otherwise |
| 3 | Chunk overlap (seconds) in the export config | Deduplicate the lookahead by timestamp | — |
| 4 | HAR v3 output: chunk boolean only, per-hand flags, **event intervals** `[start, end]` per hand, an approach score, the selected person/track id | Use what exists (§10) | Without intervals the causal link is skipped (limitation `approach_timing_unavailable`); without per-hand flags, limitation `approach_hand_unknown` |
| 5 | Whether C3 persists the HAR v3 JSON per chunk, and where | Read it (`--har-json`) | Invoke HAR v3 in-process; never change HAR v3's JSON contract |
| 6 | `object_detection/analyze_session`: does it expose **per-frame, per-hand** fused labels (not only `practical_trace`)? | Use the per-frame labels | Add a small function that returns them; the trace stays debug-only |
| 7 | Does HOI expose the per-frame hold-interaction score and sub-threshold candidates, plus unknown reasons? | Use them (§6.2) | Patch the adapter to keep raw DETR scores (low effort: DETR already produces them). Until then, run in `label_only` mode (§6.4) |
| 8 | How HOI maps hands to a person (pose wrists? per-person crop?) | Bind it to the HAR v3 person (§5.3) | — |
| 9 | Can HOI run on an explicit list of frames, in mini-batches? | Incremental lookahead with early stop | Run the whole prefix up to the cap; early stop still applies to the *decision* |
| 10 | Whether C3 knows "session closed" and "chunk N+1 ready" | Pass `--next-chunk-status` explicitly | Use `auto` (§16.1), which never infers `session_ended` |
| 11 | The body-contact geometry HAR v3 uses (wrist–torso distance normalized by torso size) | Reuse the same definition for the `on_body` flag and the release zone (§6.3) | Implement it from `poses_full.npy` with the same keypoints |

---

## 5. Input normalization

### 5.1 Timeline

- Frames are ordered by timestamp, never by directory listing. Each frame owns a slot `[t, t + 1/fps)`.
- `chunk_start = t_first`; `chunk_end = t_last + 1/fps`; `duration = chunk_end − chunk_start`. A short last chunk keeps its real length; nothing is padded.
- **Missing frames:** if `t_{k+1} − t_k > 1.5/fps`, the hole is inserted as unobserved time for both hands. It counts like `unknown`: it is never evidence, and it can be bridged only if it is short (§7.3).
- Missing or invalid `export_fps`, non-monotonic timestamps, or frames that cannot be aligned with poses lead to `indeterminate / input_invalid`, exit 10.

### 5.2 Next-chunk alignment (overlap)

Next-chunk frames are used only if `t > alarm.chunk_end − 0.5/fps`. Frames that duplicate the overlap are dropped. Lookahead windows are measured as `r = t − alarm.chunk_end`. If the next chunk has its own `export_fps`, it is used for that chunk's slots: the algorithm works in time, so mixed rates are fine.

### 5.3 Person and hands

- The analysed person is **the person HAR v3 evaluated** (its selected track). If HAR v3 has no selected person, or HOI cannot be bound to that person's wrists, the result is `indeterminate / ambiguous_person`.
- Frame-level ambiguity: if another person's wrist lies within `person_conflict_radius` (normalized by torso length) of a primary wrist, that hand-frame becomes `unknown` with reason `ambiguous_person`. If that affects more than 30 % of a hand's frames, the limitation `multi_person_contamination` is added. This loses far less coverage than marking every multi-person chunk indeterminate.
- **Left/right consistency:** before HOI labels are attached, track the two wrists frame to frame and correct side swaps by minimum-displacement assignment between consecutive frames. Swaps are common in back views. Each correction is counted in debug (`side_swaps_corrected`); the transfer guard (§11.1) is the second line of defence.

---

## 6. Frame-level evidence (HOI adapter contract)

### 6.1 What the adapter returns

For every frame and hand of the resolved person:

```python
@dataclass(frozen=True)
class FrameObs:
    t: float                  # session-relative seconds
    slot: float               # 1 / export_fps of its chunk
    hand: Literal["left", "right"]
    hoi_label: Literal["holding", "empty", "unknown"]   # existing per-frame fused label
    p_hold: float | None      # max 'hold'-type interaction score bound to this hand,
                              # including sub-threshold candidates down to ~0.05 (0.0 if none)
    vis: float | None         # hand visibility in [0,1] (e.g. clipped wrist keypoint confidence,
                              # in-frame, minimum hand-box size)
    on_body: bool             # wrist inside the body-contact zone (HAR v3 geometry)
    unknown_reason: str | None   # wrist_not_visible | occluded | blur | pocket_not_evaluated |
                                 # ambiguous_person | low_confidence | hoi_error
```

The labels are **per-frame** fused labels. `practical_trace` output is never used for decisions; it is kept only in debug for comparison with the Tk viewer.

### 6.2 Frame evidence `e`

- `holding` frame: `e = p_hold`.
- `empty` frame: `e = (1 − p_hold) · vis`. Absence is only as credible as the view of the hand. This is why the adapter must keep sub-threshold `p_hold`: an "empty" frame whose best hold candidate scored 0.45 is weak evidence.
- `unknown` frame: no evidence.

### 6.3 Gating to the final label `y ∈ {H, E, U}`

```text
H  if hoi_label == holding and e ≥ frame_min_evidence
E  if hoi_label == empty   and e ≥ frame_min_evidence        (zone = at_body if on_body else off_body)
U  otherwise (unknown_reason records why: low_confidence, pocket_not_evaluated, …)
```

**Both zones count as release evidence.** An empty at the body is what HOI typically reports while an item is pushed into a pocket or under a jacket, and that is the event the filter exists to keep. Its misleading reading (the object is only hidden by the hand or the torso and comes back out) is handled by the return veto: the hand reappears holding within the chunk or within the next-chunk window → FP (§8, §9). Every E segment reports `at_body_fraction`; the event reports `release_zone ∈ {off_body, at_body, mixed}`.

A hand that stays inside the pocket (HOI `empty`, wrist at the body) until the end of the alarm chunk and through the next-chunk window is therefore a confirmed `TRANSITION` → `tentative_theft`, not `wrists_not_visible`.

HOI `unknown` with reason `pocket_not_evaluated` stays U, as spec §2.6 says. The option `body_zone_unknown_counts_as_release` (default `false`) would treat U frames with a visible wrist at the body, after a confirmed hold, as release evidence. In v1 it is not needed: that case ends in `wrists_not_visible`, which is `indeterminate` at the v1 policy value of 0.50, so the alarm is kept anyway.

### 6.4 Label-only mode (degraded)

If scores are not available yet, the adapter uses `e = label_only_evidence` (default 0.75) for H and E frames. The output carries `confidence_method: "label_only_constant"` and the limitation `label_only_confidence`. Decisions then come from the temporal logic alone, and every reported confidence equals the constant. This mode lets the filter run, but production enforcement should wait for real scores (§19).

---

## 7. Temporal rule

### 7.1 Choice and rejected options

**Adopted:** Option A in seconds, with flicker-to-unknown despeckling and bridging of short unknown gaps ("A+").

| Option | Verdict | Reason |
|---|---|---|
| A, strict consecutive runs | Rejected as-is | One blurred frame inside a 2-frame (3 fps) empty run destroys it, and fast hand motion during a hide is exactly when blur happens |
| B, `practical_trace` 2 s on / 3 s off | Rejected | A 3 s release cannot confirm a hide after t ≈ 5 s of an 8 s chunk, and 2 s of holding misses quick grab-and-stash gestures |
| C, 1 Hz buckets | Rejected | One frame decides a whole second (fragile), bucket edges depend on sampling phase (3 vs 6 fps jitter), and it erases sub-second ordering |
| D, alarm + next-chunk window | Kept as **scope**, not as a rule | It still needs an evidence rule. Next-chunk frames may only *veto* or *complete* hands that need lookahead; they never rewrite other hands (§9) |

### 7.2 The 1/3 s grid

Frame periods are 1/3 s and 1/6 s. Every duration that is a multiple of 1/3 s is an integer number of frames at **both** rates, so effective thresholds are identical. Durations are compared with a tolerance: `D satisfies T ⇔ D ≥ T − 0.02 s`. Any retuned value must stay on the grid while 3 fps and 6 fps sessions coexist (`config.py` validates this and warns otherwise).

### 7.3 Algorithm (per hand, pure)

Input: time-ordered `(t, slot, y, e)` with `y ∈ {H, E, U}` (missing slots inserted as U).

**Step 1 — despeckle.** Remove U frames to form the evaluable subsequence. Find the maximal runs of equal labels in it. A run is a **blip** if (a) its evidence duration (`n · slot`) is ≤ `flicker_max_s`, and (b) its nearest evaluable neighbours on *both* sides exist and both carry the opposite label. Set blip frames to U with reason `flicker`. This is a single, non-iterative pass. Edge runs (no neighbour on one side) are never blips. A blip is never flipped to the opposite label, because flipping would fabricate evidence.

**Step 2 — segment with bridging.** Walk the sequence. A segment of label L is a maximal group of L frames in which consecutive L frames are separated only by U time (no opposite-label frame) and every such U gap is ≤ `unknown_bridge_max_s`. For each segment, record:

- `start = t(first L)`, `end = t(last L) + slot`;
- `evidence_s = Σ slot` over its L frames only (U never counts);
- `c = mean(e)` over its L frames;
- `at_body_fraction` (E segments only): share of its E frames with `on_body = true`.

**Step 3 — confirmation.**

- The first holding segment is confirmed if `evidence_s ≥ hold_confirm_s` (1.00 s).
- An empty segment is confirmed if `evidence_s ≥ empty_confirm_s` (0.67 s) **and** a confirmed holding segment ended before it started.
- A **re-hold** (a holding segment after a confirmed release) is confirmed at `return_confirm_s` (0.67 s). A returning object needs less proof than a first pickup, and the same threshold applies inside the chunk and in the next chunk.

Unconfirmed segments are kept in debug and used for purity (§12) and for "partial release" detection (§8). They never confirm a state.

### 7.4 Default parameters and frame equivalents

| Parameter | Seconds | @3 fps | @6 fps | Purpose |
|---|---:|---:|---:|---|
| `hold_confirm_s` | 1.00 | 3 | 6 | first holding phase |
| `empty_confirm_s` | 0.67 | 2 | 4 | visible-empty phase after a hold |
| `return_confirm_s` | 0.67 | 2 | 4 | re-hold after a release (in-chunk or next chunk) |
| `flicker_max_s` | 0.34 | 1 | ≤2 | blip size turned into U |
| `unknown_bridge_max_s` | 0.67 | ≤2 | ≤4 | U gap bridged inside a segment |
| `still_holding_max_tail_gap_s` | 1.00 | 3 | 6 | max unobserved tail for `still_holding` |
| `never_held_max_unobserved_gap_s` | 2.00 | 6 | 12 | longest blind interval, head and tail included |
| `next_return_onset_window_s` | 1.33 | frame 4 | **frame 8** | spec's early-stop example, exactly |
| `unseen_resolve_window_s` | 2.67 | frame 8 | frame 16 | next-chunk window to see the hand after a turn-away |
| `transfer_window_s` | 1.00 | 3 | 6 | hand-to-hand transfer guard |
| `approach_link_tolerance_s` | 1.00 | 3 | 6 | approach ↔ transition timing tolerance |
| `min_chunk_duration_s` | 2.00 | 6 | 12 | below this, `insufficient_duration` |

The operator's example (7 frames of holding, then visible empty) is 2.33 s of holding at 3 fps and 1.17 s at 6 fps. Both clear 1.00 s.

---

## 8. Per-hand outcome

### 8.1 Outcome classes (computed on the alarm chunk)

Let `H*` be the last confirmed holding segment (first hold or re-hold).

| Outcome | Condition | Needs lookahead? |
|---|---|---|
| `NEVER_HELD` | no confirmed holding segment **and** the coverage gates in §8.2 pass | no |
| `UNRESOLVED` | no confirmed holding segment and the coverage gates fail | no (blocks FP) |
| `STILL_HOLDING` | `H*` exists, no confirmed release ever happened before it, there is **no** E evidence after `H*`, and `chunk_end − H*.end ≤ still_holding_max_tail_gap_s` | no |
| `RETURNED_IN_CHUNK` | `H*` is a confirmed re-hold after an earlier confirmed release, with the same tail conditions as `STILL_HOLDING` | no |
| `TRANSITION` | a confirmed empty segment starts after `H*` ends | **yes** (veto) |
| `OPEN_AFTER_HOLD` | `H*` exists, no confirmed empty after it, and the tail is unobserved or holds only *unconfirmed* E evidence (a partial release) | **yes** (resolve) |

The **last cycle decides**. Hold → shelf → pick another item → hide ends in `TRANSITION` (a theft candidate). Hide → pick another item ends in `RETURNED_IN_CHUNK` (FP, the identity limitation applies).

For `TRANSITION`, the record keeps `hold_seg = H*`, `empty_seg` = the first confirmed empty segment after `H*`, `release_t = H*.end`, `tail_unobserved_s` after the last evidence, and `release_zone` (from the empty segment's `at_body_fraction`: ≥ 0.8 → `at_body`, ≤ 0.2 → `off_body`, else `mixed`).

### 8.2 The `never_held` gates (per hand)

All of these must hold:

- `coverage = evaluable_s / duration ≥ never_held_min_coverage` (0.60);
- the longest unobserved interval, **including the head** (chunk start → first evaluable frame) and the tail, is ≤ `never_held_max_unobserved_gap_s` (2.00 s);
- there is at least one confirmed **empty** segment (positive evidence of an empty hand, not just "no holding seen").

The head rule exists because an object picked up in `chunk_{N−1}` can be carried in while the hand is hidden and stashed before it is visible again. Without the rule, that hand reads as "never held" and a real theft is suppressed.

---

## 9. Next-chunk lookahead

### 9.1 When

Only if HAR v3 reported `approach` and at least one hand is `TRANSITION` or `OPEN_AFTER_HOLD`. This is the **lookahead set** `L`. Hands outside `L` are frozen: their alarm-chunk outcome is final, so a `STILL_HOLDING` hand can never become a transition because of next-chunk frames.

If HAR v3 is `no_approach`, no lookahead happens: a theft is impossible.

### 9.2 Windows and scan cap (time relative to the alarm chunk's end, `r`)

- **Return veto** (hands in `L`): a holding segment of a hand in `L` whose **onset** satisfies `r_start ≤ next_return_onset_window_s` and that reaches `return_confirm_s` of evidence is a **return**. Confirmation may extend past the onset window.
- **Resolution** (`OPEN_AFTER_HOLD` hands): the hand's first confirmed state in the next chunk must start within `unseen_resolve_window_s`. If that state is **E**, the hand becomes `TRANSITION` (`empty_in_next_chunk = true`). If it is **H**, it is a return. If neither appears, the hand stays open and finalizes as `wrists_not_visible`.
- **Scan cap** (derived, not configured): `cap = max(onset_window + return_confirm, unseen_window + max(empty_confirm, return_confirm))` when an `OPEN_AFTER_HOLD` hand is present (3.33 s by default); otherwise `onset_window + return_confirm` (2.00 s). Frames beyond the cap are never read.
- Holding segments whose onset falls outside the applicable window become U, so a later pickup cannot veto.

### 9.3 Processing (merged timeline, incremental, early stop)

```text
frames_next = next-chunk frames with r ∈ [0, cap), deduplicated (§5.2)
for batch in mini_batches(frames_next, size = round(0.67 · fps)):      # 2 frames @3 fps, 4 @6 fps
    obs += hoi.infer(batch)                                             # cached
    for h in L: outcome[h] = classify_hand(alarm_obs[h] + obs[h], window_rules)
    for h in L with a confirmed return: outcome[h] = RETURNED_NEXT_CHUNK     # that hand only
    if every h in L is RETURNED_NEXT_CHUNK: → stop (combine gives FP holding_returns_next_chunk)
    if every h in L is decided and r ≥ onset_window + return_confirm: → stop
```

Re-running the pure classifier on the merged list after each batch is cheap: at most about 70 frames.

**A return vetoes only the hand that returned** (`return_veto_scope: hand`, the default). If the other hand also completed a transition and does not return, its transition stands and the alarm stays `tentative_theft`, with the limitation `other_hand_returned_holding`. The reasons:

- hands are independent once an approach exists (spec §2.5);
- the costly error is suppressing a real hide, and an alarm-wide veto would do exactly that whenever the other hand picks up the next product;
- the common real pattern fits this rule: one item goes into the pocket, the other hand puts something in the basket and takes a new item.

The residual risk is that the returning hand took the hidden object back out of the pocket; without object identity this cannot be ruled out, and the limitation reports it. `return_veto_scope: alarm` restores the spec-literal reading (any return vetoes the whole alarm). Hands outside `L` cannot veto, which keeps scenario 9 correct.

When the alarm chunk already contains a full `TRANSITION`, the next chunk is a **veto-only** check: `unknown` frames there do not weaken the transition. If the hands of `L` are evaluable for less than 50 % of the onset window, the limitation `next_chunk_veto_low_observability` is added.

### 9.4 Next-chunk status (input from C3)

| `--next-chunk-status` | Lookahead needed → behaviour | Output `next_chunk.status` |
|---|---|---|
| `ready` (+ `--next-chunk-dir`) | Validate it, then scan as in §9.3 | `examined` |
| `not_ready` | Provisional result (§9.5), `needs_next_chunk: true` | `pending` |
| `session_ended` | Finalize: `TRANSITION` is kept (limitation `next_chunk_veto_not_performed`); `OPEN_AFTER_HOLD` → `wrists_not_visible` | `session_ended` |
| `auto` (default) | A sibling `chunk_{N+1}` with a valid manifest → `ready`; otherwise → `not_ready`. **Never** inferred as `session_ended` | as resolved |
| (a ready dir that is missing or invalid) | `indeterminate / next_chunk_unavailable`, `needs_next_chunk: true`, `error.retryable: true` | `missing_on_disk` / `invalid` |
| lookahead not needed | The next chunk is not read even if provided | `not_needed` |

### 9.5 Provisional results

When the next chunk is `not_ready`:

- If any hand is `TRANSITION` with `C_theft > 0.50`: `verdict: tentative_theft`, `confidence: C_theft`, `final: false`, `needs_next_chunk: true`. This is the spec's "provisional verdict plus `needs_next_chunk`".
- Otherwise: `verdict: indeterminate`, `reason: awaiting_next_chunk`, `final: false`, `needs_next_chunk: true`, no `confidence`.
- An FP is **never** provisional; suppression waits for the full decision window.

C3 never acts on `final: false` (§16.3). Under the spec's table both cases mean "leave the alarm as is and re-invoke".

---

## 10. HAR v3 gate

### 10.1 States

| HAR v3 output | State | Effect |
|---|---|---|
| Completed, approach found | `approach` | Gate open |
| Completed, no approach | `no_approach` | No theft possible; FP via §13.2 |
| Missing, malformed, failed, timed out | `unavailable` | `indeterminate / har_v3_unavailable`. Legacy `pocket_filter` only if `har.legacy_fallback_enabled` (default false), only when v3 is *absent* (never to override a valid v3 negative), with `har_v3.source: legacy_fallback` and a limitation |

`har_v3.body_approach` in the output is `true`, `false` or `null`. A missing result is never written as `false`.

### 10.2 Confidence of a negative

A "no approach" is only as reliable as the wrists HAR could see:

```text
wrist_cov = fraction of alarm frames in the relevant interval where at least one primary wrist
            has keypoint confidence ≥ HAR v3's own threshold
relevant interval = [first confirmed hold start, chunk_end] if any hand has a confirmed hold,
                    else the whole chunk
C_no_approach = 1 − max_approach_score                          if HAR v3 exposes a score
              = no_approach_base · min(1, wrist_cov / no_approach_full_cov)   otherwise
                (defaults 0.90 and 0.60 → at wrist_cov ≤ 0.33 it drops to ≤ 0.50 → indeterminate)
```

So a hide done with the back to the camera is not suppressed as `no_body_approach` merely because HAR could not see it.

### 10.3 Causal link to the transition

Used when HAR v3 exposes approach intervals `[a_s, a_e]`; config `approach_causal_link: true`. A `TRANSITION` hand is linked if **some** approach event, on **either** hand (product rule §2.5), satisfies:

```text
a_e ≥ hold_seg.start − tol      and      a_s ≤ empty_seg.confirm_time + tol      (tol = 1.00 s)
```

`empty_seg.confirm_time` is the moment the empty segment reached `empty_confirm_s`. When the empty phase was confirmed in the next chunk, the second condition holds by construction.

- Linked → stays `TRANSITION`.
- Not linked (all approaches ended before the hold began, or started after the release was confirmed) → the hand's outcome becomes `APPROACH_UNLINKED` with `C = approach_unlinked_confidence` (policy; v1 default 0.50, which gives `indeterminate` and keeps the alarm; above 0.50 it suppresses).
- No timing available → the gate is skipped, with limitation `approach_timing_unavailable`.

This rule does **not** require the approaching hand to be the transitioning hand. It only requires the approach to be physically possible as part of the concealment. When the hands differ, the limitation `approach_hand_differs_from_transition_hand` is added, as required by spec §2.5.

---

## 11. Guards

### 11.1 Hand-to-hand transfer and left/right swap

For each `TRANSITION` hand A with `release_t`: if the other hand B has a confirmed holding segment whose **onset** lies within `[release_t − transfer_window_s, release_t + transfer_window_s]`, **and** B had E evidence (confirmed or not) within `transfer_window_s` before that onset, **and** B is still holding at the end of its observed timeline → A's outcome becomes `TRANSFER`, an FP with reason `hand_to_hand_transfer` and `C = min(c(A.hold), c(B.hold))`. The limitation `hand_side_swap_suspected` is added when B's onset and A's release fall in the same frame.

Scenario 9 is unaffected: there, B was holding from well before A's release. The rule only fires when B *gains* an object at the moment A *loses* one, which is the signature of a transfer or a side swap, not of concealment.

### 11.2 Multi-person

See §5.3. The chunk is `indeterminate` only if the HAR person cannot be resolved; otherwise contaminated frames become U.

---

## 12. Confidence

All numbers are **evidence strengths**. Until they are calibrated on labelled data (§19), the output carries `confidence_not_calibrated` in `limitations`.

**Phase confidence:** `c(seg) = mean(e)` over the segment's evidence frames. Arithmetic mean, never a product over frames: consecutive frames are correlated, and a product shrinks artificially.

**Theft (hand h):** `C_theft(h) = min(c(hold_seg), c(empty_seg) [, c_approach])`. HAR v3 is a Boolean gate; `c_approach` enters the min only if HAR v3 exposes a real score. Alarm-level: `C_theft = max_h C_theft(h)`. With 0.90 / 0.90 evidence this gives 0.90, matching the spec's example.

**FP (per hand, by outcome):**

| Outcome → reason | Formula |
|---|---|
| `NEVER_HELD` → `never_held` | `c_E · min(1, coverage / never_held_full_coverage) · purity`, where `c_E` = mean e over all E frames, `never_held_full_coverage = 0.80`, `purity = E_evidence_s / (E_evidence_s + H_evidence_s)` (unconfirmed H frames lower it) |
| `STILL_HOLDING` → `still_holding` | `c(H*)` |
| `RETURNED_IN_CHUNK` → `holding_returns_in_chunk` | `c(return segment)` |
| next-chunk return → `holding_returns_next_chunk` | `c(return segment)` (the return alone proves the hand holds something now) |
| `TRANSFER` → `hand_to_hand_transfer` | `min(c(A.hold), c(B.hold))` |
| `OPEN_AFTER_HOLD`, finalized → `wrists_not_visible` | **policy** `wrists_not_visible_confidence` = 0.50 in v1 |
| `APPROACH_UNLINKED` → `approach_not_linked_to_transition` | **policy** `approach_unlinked_confidence` = 0.50 in v1 |
| global → `no_body_approach` | `C_no_approach` (§10.2) |

Why policy constants: `wrists_not_visible` and an unlinked approach are product decisions about evidence the filter does *not* have. No HOI score measures them, so pretending otherwise (Gemini's formula even *raises* confidence as occlusion grows) would mislead. A named constant makes the policy explicit and reversible. In v1 both are **0.50**: the verdict is `indeterminate`, the alarm is kept, and the reason is still written (`policy_fp_candidate: true`) so shadow-mode data can be counted. A constant is raised above 0.50, one reason at a time, only if labelled data shows that the alarms it would suppress are almost never real hides.

**Alarm-level FP:** the **min** over the hands' FP confidences (we suppress only if confident on every hand), or `C_no_approach` for the global reason.

**Threshold:** strictly `> 0.50`. A value of exactly 0.50 gives `indeterminate`, with no `confidence` key.

---

## 13. Decision procedure (combine rule)

### 13.1 Main flow

```python
def decide(inp, cfg) -> Result:
    if inp.input_error:                       return indeterminate("input_invalid", exit=10)
    if inp.alarm.duration_s < cfg.min_chunk_duration_s - EPS:
                                              return indeterminate("insufficient_duration")
    har = inp.har
    if har.state == "unavailable" and not har.legacy_used:
                                              return indeterminate("har_v3_unavailable")
    if inp.person.status != "resolved":       return indeterminate("ambiguous_person")
    if inp.hoi.status != "ok":
        if cfg.on_hoi_failure == "har_only_fallback" and har.state == "no_approach":
            return no_approach_fp(har, limitations=["hoi_unavailable_har_only"])
        return indeterminate("hoi_failed", exit=20)

    hands = {h: classify_hand(inp.alarm_obs[h], cfg) for h in ("left", "right")}

    if har.state == "no_approach":
        return decide_no_approach(hands, har, cfg)            # §13.2

    apply_transfer_guard(hands, cfg)                           # §11.1
    apply_approach_link(hands, har, cfg)                       # §10.3
    L = [h for h in hands if hands[h].outcome in (TRANSITION, OPEN_AFTER_HOLD)]
    if L:
        st = inp.next_status
        if st == "ready":
            run_lookahead(hands, L, inp.next_frames, cfg)   # §9.3: returning hands -> RETURNED_NEXT_CHUNK
            apply_transfer_guard(hands, cfg); apply_approach_link(hands, har, cfg)  # new transitions
        elif st == "not_ready":
            return provisional(hands, cfg)                     # §9.5
        elif st in ("missing_on_disk", "invalid"):
            return indeterminate("next_chunk_unavailable", needs_next_chunk=True, retryable=True)
        elif st == "session_ended":
            finalize_open_hands(hands)                         # OPEN_AFTER_HOLD -> WRISTS_NOT_VISIBLE
            add_limitation_if_transition("next_chunk_veto_not_performed")
    else:
        next_status_out = "not_needed"
    if any(h.outcome == OPEN_AFTER_HOLD for h in hands.values()):   # lookahead window ran out
        finalize_open_hands(hands)
    return combine(hands, cfg)
```

### 13.2 No approach

```python
def decide_no_approach(hands, har, cfg):
    hoi_fp = fp_from_hands(hands, allowed={NEVER_HELD, STILL_HOLDING, RETURNED_IN_CHUNK, TRANSFER})
    if hoi_fp and hoi_fp.conf > cfg.threshold:             # scenarios 1/2 keep their HOI reason
        return hoi_fp.with_supporting("no_body_approach", har.c_no_approach)
    if har.c_no_approach > cfg.threshold:
        return fp("no_body_approach", har.c_no_approach)   # scenario 4
    return indeterminate("har_v3_low_coverage")
```

### 13.3 Combine (approach present)

```python
def combine(hands, cfg):
    T = [h for h in hands.values() if h.outcome == TRANSITION]
    if T:
        c = max(h.c_theft for h in T)
        return theft(reason_for(T), c) if c > cfg.threshold else indeterminate("low_confidence")
    if any(h.outcome == UNRESOLVED for h in hands.values()) and cfg.unresolved_hand_blocks_fp:
        return indeterminate("insufficient_evidence")
    fp_hands = [h for h in hands.values() if h.outcome in FP_OUTCOMES]
    if len(fp_hands) == 2:
        c = min(h.c_fp for h in fp_hands)
        reason = max(fp_hands, key=PRECEDENCE).reason
        return fp(reason, c) if c > cfg.threshold else indeterminate("low_confidence")
    return indeterminate("insufficient_evidence")
```

- A weak transition (≤ 0.50) on one hand **blocks** an FP from the other hand, because that hand is not FP-supported.
- `still_holding` on one hand never cancels a transition on the other (scenario 9), and neither does a next-chunk return on the other hand (§9.3; limitation `other_hand_returned_holding`).
- If the alarm-level FP confidence is ≤ 0.50 because a hand's **policy** reason sits at its v1 value of 0.50, the verdict is `indeterminate` with that policy reason in `reason` (for example `wrists_not_visible`) and `policy_fp_candidate: true`, so shadow-mode data can count these cases.
- **Reason precedence** for the alarm-level FP, from the strongest positive observation down: `holding_returns_next_chunk` > `holding_returns_in_chunk` > `hand_to_hand_transfer` > `still_holding` > `approach_not_linked_to_transition` > `wrists_not_visible` > `never_held`. Every hand's reason and confidence also appears in `supporting_fp_reasons`.
- Theft reason: `holding_then_visible_empty_next_chunk` if the max-confidence transition was confirmed in the next chunk, else `holding_then_visible_empty`.

---

## 14. Scenario table

"Next?" means whether the filter reads `chunk_{N+1}` for this alarm.

| # | Scenario | Verdict / reason | Next? | Confidence basis |
|---:|---|---|---|---|
| 1 | Never any holding, wrists mostly visible, approach or not | FP / `never_held` (if one hand fails the coverage or head gates → `indeterminate / insufficient_evidence`) | No | min over hands of `c_E · coverage factor · purity` |
| 2 | Holding the whole chunk, approach or not | FP / `still_holding` | No | `c(H*)` (min with the other hand's FP) |
| 3 | Short holding prefix → visible empty, with approach | `tentative_theft / holding_then_visible_empty`, final after the veto check; provisional (`final:false`) if next is `not_ready` | Yes (veto only) | `min(c_hold, c_empty)` |
| 4 | Same as 3, no approach | FP / `no_body_approach` | No | `C_no_approach` (wrist coverage after the hold start) |
| 5 | Holding, then turns away to the end, no next chunk | `session_ended` → reason `wrists_not_visible`: `indeterminate` in v1 (policy 0.50, alarm kept, `policy_fp_candidate: true`), FP once the policy value is raised; `not_ready` → `indeterminate / awaiting_next_chunk`, `needs_next_chunk: true` (decided by the explicit status, never guessed) | Wanted | Policy value |
| 6 | As 5, next chunk shows visible empty within 2.67 s, no hold before it | `tentative_theft / holding_then_visible_empty_next_chunk` | Yes | `min(c_hold(alarm), c_empty(next))` |
| 7 | As 5, next chunk shows holding first (or a return with onset ≤ 1.33 s) | FP / `holding_returns_next_chunk`, early stop | Yes, stops | `c(return segment)` |
| 8 | Approach on left, transition on right | `tentative_theft` + `approach_hand_differs_from_transition_hand` (subject to the causal link) | Yes (veto) | Right hand's `C_theft` |
| 9 | Both hold; right → visible empty, left still holding; approach | `tentative_theft` (right). Left is frozen (not in `L`), so it cannot veto. The transfer guard does not fire (left held long before) | Yes (veto, right only) | Right hand's `C_theft` |
| 10 | Last chunk 1–2 s | `indeterminate / insufficient_duration` (< 2.00 s) | No | — |
| 11 | Same gesture at 3 and 6 fps | Same verdict and reason (1/3 s grid). Confidence equal within the noise of the per-frame scores | Same | Same formulas |
| 12 | Overlapping chunks | Filter: per-alarm verdict; deduplicates overlapping frames in its own lookahead; reports `event.release_time_s`. **C3:** merges alarms whose release times fall within `max(overlap_s, 1.0 s)` | — | — |
| 13 | Multiple people | HAR v3's person only; conflicting frames → U; unresolvable person → `indeterminate / ambiguous_person` | Normal | Normal |
| 14 | HOI crash / missing weights / timeout | `indeterminate / hoi_failed`, `error{}`, exit 20 (option: `har_only_fallback`) | No | — |
| 15a | Next not ready yet | Provisional (§9.5), `needs_next_chunk: true` | No wait | Only on a provisional theft |
| 15b | Session ended, no next chunk recorded | Finalize from the alarm chunk (`next_chunk_veto_not_performed` if a transition) | No | Per outcome |
| 15c | Next chunk declared ready but missing or invalid on disk | `indeterminate / next_chunk_unavailable`, retryable | No | — |

Additional scenarios the tests must cover:

| # | Scenario | Expected |
|---|---|---|
| E1 | 1-frame `empty` flicker inside a holding phase (both rates) | No transition |
| E2 | Hand enters a pocket (empty while `on_body`), comes back out holding | Return → FP / `holding_returns_in_chunk` (or `_next_chunk`); a dip shorter than 0.67 s never confirms a release → `still_holding` |
| E3 | Item passed right → left (or a left/right swap) | FP / `hand_to_hand_transfer` |
| E4 | Approach at 0.5 s, pickup at 3 s, shelf return at 6 s | Reason `approach_not_linked_to_transition`: `indeterminate` in v1 (policy 0.50), FP once raised (timing available) |
| E5 | Hold → shelf → pick another → hide, approach linked | `tentative_theft` (last cycle) |
| E6 | Hide → pick another item and hold to the end | FP / `holding_returns_in_chunk` + identity limitation |
| E7 | Hand unobserved for the first 2.5 s, then visibly empty | `UNRESOLVED` → `indeterminate` |
| E8 | HAR v3 output missing | `indeterminate / har_v3_unavailable` |
| E9 | HAR `no_approach` with wrist coverage 0.25 | `indeterminate / har_v3_low_coverage` |
| E10 | Hide completes at 7.6 s (partial E at the chunk end); next chunk completes the empty phase | `tentative_theft / holding_then_visible_empty_next_chunk` |
| E11 | Never-held hand picks up an item in the next-chunk prefix | Not a veto (not in `L`) |
| E12 | Return onset at 1.50 s in the next chunk (transition case) | Ignored (outside the onset window); theft stands |
| E13 | Holding → hand into pocket (HOI `empty`, `on_body`) and it stays there to the end of the alarm chunk and through the next-chunk window | `tentative_theft`, `release_zone: at_body` |
| E14 | Both hands release; only the left returns to holding within 1.33 s of the next chunk | `tentative_theft` from the right hand + `other_hand_returned_holding` (`return_veto_scope: alarm` → FP) |

---

## 15. Output contract

### 15.1 Example (final tentative theft, 6 fps)

```json
{
  "schema_version": "1.0",
  "filter": "theft_candidate_hoi_har_v3",
  "filter_version": "1.0.0",
  "chunk_id": "chunk_003",
  "next_chunk_id": "chunk_004",
  "verdict": "tentative_theft",
  "final": true,
  "confidence": 0.86,
  "confidence_method": "hoi_phase_min; har_boolean_gate",
  "reason": "holding_then_visible_empty",
  "needs_next_chunk": false,
  "export_fps": 6.0,
  "alarm_window": {"start_s": 24.0, "end_s": 32.0, "frames": 48, "timestamp_source": "frames_meta"},
  "event": {"hand": "right", "release_zone": "off_body", "release_time_s": 26.17, "empty_confirmed_time_s": 27.0},
  "har_v3": {
    "state": "approach", "source": "har_v3", "body_approach": true,
    "approach_hands": ["left"],
    "approach_events": [{"hand": "left", "start_s": 25.6, "end_s": 26.4}],
    "approach_linked_to_transition": true, "wrist_coverage": 0.88
  },
  "hands": {
    "left": {
      "outcome": "NEVER_HELD", "reason": "never_held", "fp_confidence": 0.84,
      "phases": ["empty"],
      "segments": [{"label": "empty", "start_s": 24.0, "end_s": 32.0, "evidence_s": 7.2, "mean_evidence": 0.86, "confirmed": true}],
      "coverage": 0.90, "max_unobserved_gap_s": 0.5
    },
    "right": {
      "outcome": "TRANSITION", "reason": "holding_then_visible_empty",
      "phases": ["holding", "empty"],
      "holding_confidence": 0.91, "empty_confidence": 0.86, "transition_confidence": 0.86,
      "segments": [
        {"label": "holding", "start_s": 24.5, "end_s": 26.17, "evidence_s": 1.5, "mean_evidence": 0.91, "confirmed": true},
        {"label": "empty", "start_s": 26.33, "end_s": 32.0, "evidence_s": 5.0, "mean_evidence": 0.86, "confirmed": true}
      ],
      "coverage": 0.94, "flicker_frames_removed": 1, "side_swaps_corrected": 0
    }
  },
  "next_chunk": {
    "status": "examined", "frames_examined": 12, "examined_until_s": 2.0,
    "early_stop": false, "return_detected": false, "observability": 0.83
  },
  "supporting_fp_reasons": [],
  "limitations": [
    "hoi_does_not_track_object_identity",
    "approach_hand_differs_from_transition_hand",
    "confidence_not_calibrated"
  ],
  "parameters": {"hold_confirm_s": 1.0, "empty_confirm_s": 0.6667, "next_return_onset_window_s": 1.3333, "threshold": 0.5},
  "config_hash": "sha256:…",
  "timings_ms": {"har": 3, "hoi_alarm": 0, "hoi_next": 0, "total": 0}
}
```

`phases` (a list of strings) keeps the spec's minimum shape; `segments` holds the detail needed to compare with the Tk HOI viewer. `timings_ms` are filled at run time; the zeros above are placeholders.

### 15.2 Reason enum (stable)

- **tentative_theft:** `holding_then_visible_empty`, `holding_then_visible_empty_next_chunk`
- **false_positive:** `never_held`, `still_holding`, `holding_returns_in_chunk`, `holding_returns_next_chunk`, `hand_to_hand_transfer`, `no_body_approach`, `approach_not_linked_to_transition`, `wrists_not_visible`
- **indeterminate:** `awaiting_next_chunk`, `low_confidence`, `insufficient_evidence`, `insufficient_duration`, `har_v3_unavailable`, `har_v3_low_coverage`, `ambiguous_person`, `next_chunk_unavailable`, `hoi_failed`, `input_invalid`

### 15.3 Limitations enum

`hoi_does_not_track_object_identity` (always), `confidence_not_calibrated` (until calibrated), `other_hand_returned_holding`, `approach_hand_differs_from_transition_hand`, `approach_hand_unknown`, `approach_timing_unavailable`, `next_chunk_veto_not_performed`, `next_chunk_veto_low_observability`, `label_only_confidence`, `multi_person_contamination`, `hand_side_swap_suspected`, `timestamps_from_index`, `har_legacy_fallback_used`, `hoi_unavailable_har_only`.

### 15.4 JSON Schema (Draft 2020-12, core)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "theft_candidate_filter.v1.schema.json",
  "type": "object",
  "required": ["schema_version", "filter", "chunk_id", "verdict", "final", "reason",
               "needs_next_chunk", "export_fps", "har_v3", "hands", "next_chunk", "limitations"],
  "properties": {
    "schema_version": {"const": "1.0"},
    "filter": {"const": "theft_candidate_hoi_har_v3"},
    "chunk_id": {"type": "string", "minLength": 1},
    "next_chunk_id": {"type": ["string", "null"]},
    "verdict": {"enum": ["false_positive", "tentative_theft", "indeterminate"]},
    "final": {"type": "boolean"},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "reason": {"enum": [
      "holding_then_visible_empty", "holding_then_visible_empty_next_chunk",
      "never_held", "still_holding", "holding_returns_in_chunk", "holding_returns_next_chunk",
      "hand_to_hand_transfer", "no_body_approach", "approach_not_linked_to_transition",
      "wrists_not_visible", "awaiting_next_chunk", "low_confidence", "insufficient_evidence",
      "insufficient_duration", "har_v3_unavailable", "har_v3_low_coverage", "ambiguous_person",
      "next_chunk_unavailable", "hoi_failed", "input_invalid"]},
    "needs_next_chunk": {"type": "boolean"},
    "export_fps": {"type": ["number", "null"], "exclusiveMinimum": 0},
    "har_v3": {
      "type": "object",
      "required": ["state", "source", "body_approach"],
      "properties": {
        "state": {"enum": ["approach", "no_approach", "unavailable"]},
        "source": {"enum": ["har_v3", "legacy_fallback", "none"]},
        "body_approach": {"type": ["boolean", "null"]}
      }
    },
    "hands": {
      "type": "object",
      "required": ["left", "right"],
      "properties": {"left": {"$ref": "#/$defs/hand"}, "right": {"$ref": "#/$defs/hand"}}
    },
    "next_chunk": {
      "type": "object",
      "required": ["status"],
      "properties": {"status": {"enum": ["not_needed", "examined", "pending", "session_ended", "missing_on_disk", "invalid"]}}
    },
    "limitations": {"type": "array", "items": {"type": "string"}, "contains": {"const": "hoi_does_not_track_object_identity"}},
    "error": {
      "type": "object",
      "required": ["code", "message", "retryable"],
      "properties": {"code": {"type": "string"}, "message": {"type": "string"}, "retryable": {"type": "boolean"}}
    }
  },
  "$defs": {
    "hand": {
      "type": "object",
      "required": ["outcome", "phases"],
      "properties": {
        "outcome": {"enum": ["NEVER_HELD", "UNRESOLVED", "STILL_HOLDING", "RETURNED_IN_CHUNK", "TRANSITION",
                             "OPEN_AFTER_HOLD", "TRANSFER", "APPROACH_UNLINKED", "WRISTS_NOT_VISIBLE",
                             "RETURNED_NEXT_CHUNK", "NOT_EVALUATED"]},
        "phases": {"type": "array", "items": {"enum": ["holding", "empty", "unknown"]}}
      }
    }
  },
  "allOf": [
    {"if": {"properties": {"verdict": {"enum": ["false_positive", "tentative_theft"]}}},
     "then": {"required": ["confidence"], "properties": {"confidence": {"exclusiveMinimum": 0.5}}}},
    {"if": {"properties": {"verdict": {"const": "indeterminate"}}},
     "then": {"not": {"required": ["confidence"]}}},
    {"if": {"properties": {"needs_next_chunk": {"const": true}}},
     "then": {"properties": {"final": {"const": false}}}},
    {"if": {"properties": {"verdict": {"const": "false_positive"}}},
     "then": {"properties": {"final": {"const": true}}}}
  ]
}
```

---

## 16. CLI and C3 integration

### 16.1 CLI

```bash
python -m theft_filter.cli /path/session/chunk_003 \
    [--next-chunk-dir /path/session/chunk_004] \
    [--next-chunk-status {ready,not_ready,session_ended,auto}]   # default auto
    [--har-json /path/session/chunk_003/har_v3_report.json]       # else run HAR v3 in-process
    [--config theft_filter.yaml] [--cache-dir /var/cache/kanvis/theft_filter] \
    [--debug]                                                      # adds per-frame tables to the JSON
```

The package location is to be aligned with the repository layout after Step 0. A separate entry point is used; HAR v3's report and contract are left untouched.

### 16.2 stdout, stderr and exit codes

- **stdout:** exactly one JSON document, always, including errors. If the failure happens before any output can be built, a minimal `indeterminate / input_invalid` document is printed.
- **stderr:** logs, timings, tracebacks.
- **Exit codes:** `0` for any computed result (theft, FP, indeterminate, provisional); `2` for a CLI usage error (argparse's own code); `10` for an input or manifest error; `20` for an HOI or HAR runtime failure. C3 parses stdout on every exit code.

### 16.3 C3 rules

| Filter output | C3 action |
|---|---|
| `final: true`, `false_positive`, `confidence > 0.50` | Suppress or mark the alarm as FP (in **enforce** mode; in shadow mode, log only) |
| `final: true`, `tentative_theft`, `confidence > 0.50` | Keep it as tentative concealment; no stash location is claimed |
| `final: false` or `indeterminate` | Leave the alarm as the theft model left it |
| `needs_next_chunk: true` | Register `(session, alarm_chunk)` as pending. When `chunk_{N+1}` becomes ready (the same event that launches HAR v3 on it), re-invoke with `--next-chunk-dir … --next-chunk-status ready`. When the session closes without it, re-invoke with `session_ended`. Same one-job-per-chunk-path pattern as HAR v3 |
| Non-zero exit / `error` | Leave the alarm unchanged; retry only if `error.retryable` |
| Two alarms (adjacent or overlapping chunks) whose `event.release_time_s` lie within `max(chunk_overlap_s, 1.0 s)` | Count one physical event; keep the earliest final verdict as canonical |

### 16.4 Shadow mode

Run the filter alongside today's HAR-v3-only follow-up and log both verdicts per alarm. Enable enforcement only after the review in §19.

### 16.5 Runtime and caching

- The alarm volume is low, so per-invocation model loading is acceptable for v1. Model load and per-frame inference are measured separately (`timings_ms`), p50/p95 are reported at 3 fps and 6 fps, and no number is promised before measuring.
- **HOI cache:** per-frame `FrameObs` are stored under `--cache-dir`, keyed by `(chunk path, frame file name + size + mtime, HOI model version, adapter version)`. A `needs_next_chunk` re-invocation then infers only the next-chunk prefix, and a next chunk that later becomes an alarm chunk reuses its cached prefix. The source chunk directories are never written to.
- No temporal subsampling of the alarm chunk in v1. If ever needed, 6 fps → 3 fps (every second frame) preserves the 1/3 s grid; nothing coarser is allowed.
- A warm worker (a persistent process behind the same CLI and JSON) is a later optimization, used only if model load dominates the measured latency.

---

## 17. Configuration (single block)

```yaml
filter_name: theft_candidate_hoi_har_v3
verdict:
  threshold: 0.50                      # strictly greater than
evidence:
  frame_min_evidence: 0.45             # same floor as HOI fusion holding_min_score
  body_zone_unknown_counts_as_release: false   # spec §2.6 literal; at_body `empty` always counts
  label_only_evidence: 0.75            # used only if HOI scores are unavailable
temporal:                              # seconds; keep on the 1/3 s grid; compared with eps = 0.02 s
  hold_confirm_s: 1.0
  empty_confirm_s: 0.6667
  return_confirm_s: 0.6667
  flicker_max_s: 0.34
  unknown_bridge_max_s: 0.6667
  still_holding_max_tail_gap_s: 1.0
  min_chunk_duration_s: 2.0
never_held:
  min_coverage: 0.60
  full_coverage: 0.80
  max_unobserved_gap_s: 2.0
lookahead:
  next_return_onset_window_s: 1.3333   # = frame 8 @6 fps, frame 4 @3 fps
  unseen_resolve_window_s: 2.6667
  low_observability_ratio: 0.50
  return_veto_scope: hand              # or alarm (spec-literal)
guards:
  transfer_window_s: 1.0
  approach_causal_link: true
  approach_link_tolerance_s: 1.0
  person_conflict_radius_torso: 0.35
har:
  legacy_fallback_enabled: false
  no_approach_base: 0.90
  no_approach_full_cov: 0.60
policy_confidence:                     # product knobs: > 0.50 suppresses, ≤ 0.50 keeps the alarm
  wrists_not_visible: 0.50             # v1: indeterminate until shadow data
  approach_unlinked: 0.50              # v1: indeterminate until shadow data
policy:
  fully_occluded_policy: indeterminate
  on_hoi_failure: indeterminate        # or har_only_fallback
  unresolved_hand_blocks_fp: true
runtime:
  cache_enabled: true
  lookahead_batch_s: 0.6667
```

`config_hash` (sha256 of the canonicalized config) is written in every output.

---

## 18. Module layout

```text
theft_filter/
  __init__.py
  config.py            # FilterConfig (frozen dataclass), YAML loader, 1/3 s grid validation, hash
  types.py             # FrameObs, Segment, HandResult, HarResult, FilterInputs, FilterResult, enums
  io/chunk.py          # manifest, export_fps, timestamps, gaps, overlap dedupe
  adapters/har.py      # read HAR v3 JSON or call it in-process; tri-state; events; wrist coverage
  adapters/person.py   # primary person binding, left/right swap correction, on_body geometry
  adapters/hoi.py      # per-frame fused labels + scores; cache; incremental inference
  core/frames.py       # evidence and gating (§6)
  core/segments.py     # despeckle, bridge, segments, confirmation (§7)
  core/hand.py         # outcome classes, never_held gates (§8)
  core/lookahead.py    # merged-timeline state machine, early stop (§9)
  core/guards.py       # transfer / swap, approach causal link (§10.3, §11)
  core/confidence.py   # §12
  core/combine.py      # §13
  core/result.py       # JSON assembly
  cli.py
  schema/theft_candidate_filter.v1.schema.json
  INTEGRATION_NOTES.md # Step-0 findings
  tests/
    synth.py           # continuous-time gesture generator
    test_segments.py  test_hand.py  test_lookahead.py  test_combine.py
    test_scenarios.py test_fps_invariance.py  test_schema_cli.py
```

---

## 19. Tests (no GPU) and validation

### 19.1 Synthetic generator

Gestures are described in **continuous time**:

```python
gesture = [("H", 0.0, 2.3, 0.9), ("U", 2.3, 2.7), ("E", 2.7, 8.0, 0.88)]
sample(gesture, fps=3|6, phase_offset_s=0|1/12|1/6, noise=[flicker(at=1.0), swap(at=…), on_body(…)])
```

Each case is sampled at both rates and at several phase offsets. Scenario 11 is asserted as an identical verdict and reason whenever every phase edge is at least 1/3 s away from a threshold.

### 19.2 Required test groups

1. Segments: despeckle (edge runs are never blips), bridging limits, unknown never counts as evidence, thresholds at exactly n and n−1 frames at both rates.
2. Hand outcomes: every class in §8.1, including the last-cycle rule (E5, E6) and the never-held head and gap gates (E7).
3. Lookahead: the onset-window boundary (frame 8 @6 fps included, frame 9 excluded; frame 4 @3 fps included), return confirmation crossing the onset window, early stop (the next-chunk iterator **raises** if read past the cap or after a veto), frozen non-`L` hands (scenario 9), resolution of `OPEN_AFTER_HOLD` (scenarios 6 and 7), deduplication of overlapping frames, E10, E11, E12.
4. HAR: the three states, the coverage-scaled negative (E9), causal link on and off and without timing (E4), the legacy fallback flag.
5. Guards: transfer and side swap (E3) versus scenario 9.
6. Combine: every row of §14, reason precedence, a weak transition blocking an FP, max and min aggregation.
7. Thresholds: a confidence of exactly 0.50 → `indeterminate` with no key; 0.5001 passes.
8. Errors: missing fps, misaligned frames, HOI exception (exit 20), next chunk missing on disk (retryable).
9. Contract: every output validates against the schema; stdout holds exactly one JSON document for every exit code; `final:false` ⇒ never an FP.

### 19.3 Real-chunk dry run

Only if HOI weights and sample chunks are available on the host. Otherwise the deliverable states: **"GPU HOI inference was not run; validation used synthetic timelines only."**

### 19.4 Calibration and validation (before enforcement)

- **Labelled set:** historical alarm chunks, plus alarm chunks produced by running the theft model offline over the existing theft-clip library. Classes: true hides (including back-facing endings and hides near chunk boundaries), shelf returns, never-held, still-carrying, hand transfers, multi-person, short last chunks. Stratify by 3 fps and 6 fps.
- **Primary metric:** the true-theft suppression rate (FP verdicts on real hides), which must stay near zero, **subject to which** the FP-suppression rate is maximized. Also report the **decision rate** (the non-indeterminate share) and the rate of `tentative_theft` on non-thefts.
- **Sweep, small grid, on the 1/3 s grid:** `hold_confirm_s ∈ {0.67, 1.0, 1.33}`, `empty_confirm_s ∈ {0.67, 1.0}`, `next_return_onset_window_s ∈ {1.0, 1.33, 2.0}`, `frame_min_evidence ∈ {0.4, 0.5, 0.6}`, policy confidences {0.50, 0.60}. Keep a held-out split; do not tune the temporal parameters and calibrate confidence on the same small sample.
- **Confidence calibration (v1.1):** isotonic regression of `C_theft` and of the evidence-based FP confidences on held-out labels, keeping the 0.50 operating point semantically fixed. Remove `confidence_not_calibrated` afterwards.
- **Per-reason audit:** review a sample of each FP reason by hand. `wrists_not_visible` and `approach_not_linked_to_transition` are policy reasons that v1 logs without suppressing. Raise either above 0.50 only if its logged cases are almost never real hides.

---

## 20. Risks and explicit limitations

1. **No object identity.** A different item picked up after a hide is treated as a return, so FP. Reported in every output; re-identification is out of scope.
2. **Independent hands.** An approach on one hand plus a transition on the other may be unrelated. Kept as the v1 product rule, flagged in `limitations`, and partly mitigated by the causal link (timing only, not hand identity).
3. **Visibility.** Hides where the wrist truly disappears (back to the camera) and never reappears within the windows end in `wrists_not_visible`, which is `indeterminate` in v1. Putting one's *own* item (phone, wallet) into a pocket looks the same as a hide to HOI, which has no object identity; it stays `tentative_theft` for the later stash-location filter.
4. **Small hands at 1280×720 and about 3 m.** HOI `unknown` may dominate, so the decision rate could be low. Measure it first (shadow mode); higher export fps helps temporal coverage, not resolution.
5. **Confidence is not a probability** until it is calibrated.
6. **Hides straddling the chunk boundary.** If a hand is still holding at the alarm chunk's end, that alarm resolves to `still_holding` (FP) even if the hide happens 0.5 s into the next chunk. Detecting it relies on the theft model firing on the next chunk, which is then filtered on its own; C3 deduplication (§16.3) prevents double counting.
7. **HAR v3 timing granularity.** If its approach intervals are coarse, the causal-link tolerance (1.0 s) may need widening; it is checked during validation.
8. **Left/right correction** depends on pose quality; residual swaps are caught by the transfer guard and reported.

---

## 21. Open questions for the product owner (defaults already chosen)

1. Fully occluded chunk (no evaluable hand evidence at all): `indeterminate` (default) or `false_positive`?
2. HOI down: spec-literal `indeterminate` (default), or fall back to today's HAR-v3-only suppression?
3. Keep the causal approach link on by default? (Recommended: yes; it only removes physically impossible concealments.)
4. Accept the hand-to-hand transfer guard as an FP rule? (Recommended: yes.)
5. `wrists_not_visible` and `approach_not_linked_to_transition`: v1 keeps the alarm (0.50) although spec §2.6 calls the former an FP. Confirm this deviation; raise each above 0.50 only after shadow-mode data.
6. Return veto scope: per hand (default) or alarm-wide (spec-literal §2.9)?

---

## 22. Out of scope (unchanged from the spec)

Stash location, theft-model retraining, object re-identification, Triton or container deployment, changes to HAR v3's JSON for other consumers, and changing the export fps.
