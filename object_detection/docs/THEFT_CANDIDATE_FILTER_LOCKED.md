# Theft-candidate filter — locked decisions for implementation

**Status:** locked for implementation.  
**Base design:** `THEFT_CANDIDATE_FILTER_DESIGN_CLAUDE.md` as sent by the author as **v1.1** (the copy currently in this repo is still **v1.0** and must not be followed where it disagrees with this file).  
**Product spec:** `docs/THEFT_CANDIDATE_FILTER_HOI_HAR_SPEC.md`.

If v1.0 text and this file conflict, **this file wins**.

---

## 1. What stays from Claude

- Host process, one JSON on stdout, launched by C3 like `har_v3_report.py`. No Triton.
- Temporal rule **A+** on a **1/3 s grid**: `hold_confirm_s = 1.00`, `empty_confirm_s = 0.67`, `return_confirm_s = 0.67`, flicker `0.34`, unknown bridge `0.67`. Same effective time at 3 fps and 6 fps.
- Decisions use **per-frame fused HOI labels**, never `practical_trace`.
- HAR v3 states: `approach` / `no_approach` / `unavailable`. Missing HAR is **indeterminate**, never a false positive.
- Hands are independent after any body approach. Hand-to-hand transfer in a 1 s window is an FP (`hand_to_hand_transfer`).
- `never_held` needs coverage, a bounded blind gap (including the chunk head), and positive empty evidence.
- Next chunk is read only for hands that held and then are not holding. Windows: return onset **1.33 s**, turn-away resolve **2.67 s**. Deduplicate overlap by timestamp.
- Confidence is evidence strength, threshold **strictly > 0.50**. `indeterminate` has no `confidence` field.
- C3 acts only when `final: true`. Provisional results (`final: false`, `needs_next_chunk: true`) leave the alarm as the theft model left it.
- **Shadow mode first.** Compute and store the JSON. Do not suppress production alarms until a labelled review says true-theft suppression is near zero.
- Pure `core.decide` with synthetic tests. HOI and HAR are adapters.

## 2. Overrides (v1.1 product answers)

### 2.1 Empty at the body confirms the release

`empty_requires_off_body: false`.

An HOI `empty` label with the wrist **on the body** (pocket or torso) **is** visible-empty evidence. That is the concealment the filter must keep.

- A later confirmed `holding` on **that same hand** (inside the chunk, or with onset ≤ 1.33 s in the next chunk) is a return and makes **that hand** an FP.
- If the hand stays at the body, HOI stays `empty`, and no return appears: outcome is **`tentative_theft`**, not `wrists_not_visible`.
- Record `release_zone`: `at_body` | `off_body` | `mixed` (share of the confirming empty evidence that was `on_body`). Stash location is still out of scope; this field is only a hint for the later filter.
- If HOI emits `unknown` / `pocket_not_evaluated` instead of `empty`, that frame is **not** empty. The hand can still end as `wrists_not_visible`, which in v1 does **not** suppress (§2.3).

### 2.2 Return veto is per hand

`return_veto_scope: hand` (default).

A confirmed return cancels only the transition of **that** hand. Another hand that still has a valid holding → empty transition can still yield `tentative_theft`.

If the other hand returns to holding, add limitation `other_hand_returned_holding`. Config `return_veto_scope: alarm` restores “any return kills the alarm” and is **not** the v1 default.

### 2.3 Policy reasons do not suppress in v1

| Reason | v1 confidence | v1 verdict |
|---|---|---|
| `approach_not_linked_to_transition` | `0.50` | `indeterminate` (threshold is strictly greater than 0.50) |
| `wrists_not_visible` | `0.50` | `indeterminate` |

Still emit the reason, plus `policy_fp_candidate: true`, so shadow logs can be counted. Raise **one** constant above 0.50 only after labelled data show that reason almost never hides a real theft.

Evidence-based FP reasons (`never_held`, `still_holding`, `holding_returns_in_chunk`, `holding_returns_next_chunk`, `hand_to_hand_transfer`, `no_body_approach` when wrist coverage supports it) still suppress when their confidence is **> 0.50**.

### 2.4 Frame evidence floor

`frame_min_evidence: 0.45`, aligned with HOI fusion `holding_min_score` (0.45). Do not apply a second 0.50 cut on labels that fusion already accepted.

`label_only` mode (constant evidence, no raw scores) may run in shadow. Do not enforce suppression from `label_only` results.

## 3. Implementation order

1. Replace any v1.0 rule that still says “empty on body → unknown” or “policy FP at 0.60 / 0.70”.
2. Step 0 notes from Claude §4 (`INTEGRATION_NOTES.md`): manifest fps, timestamps, where C3 stores HAR v3 JSON, per-frame HOI labels. Known already: `analyze_session` exposes per-frame fused `holding` / `empty` / `unknown`.
3. Pure core + synthetic tests, including: pocket `empty` + `on_body` → theft; same hand returns holding → FP for that hand only; other hand returns → theft stands + `other_hand_returned_holding`; `unknown` at pocket → indeterminate `wrists_not_visible` with `policy_fp_candidate`; 3 fps and 6 fps of the same timeline → same verdict.
4. CLI on one alarm chunk. Shadow JSON only.
5. Do not wire C3 suppression in this pass.
