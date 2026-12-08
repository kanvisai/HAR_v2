# Theft-candidate filter: HOI-DETR + HAR v3 (problem spec)

Specification for an implementation agent. This document defines the **product problem**, the **decisions already made**, the **temporal options still open**, and the **scenarios that must be handled**. It is not an implementation design.

Related code today:

- HAR v3 hand-to-body, launched per chunk by orchestrator **C3**: `docs/HAR_V3_C3_INTEGRATION.md`, `har/har_v3_report.py`, `har/har_v3_export.py`.
- Legacy hand-to-body / pocket policy: `har/pocket_filter/` (context only; v3 is the body-approach signal for this filter).
- HOI-DETR hand-object pipeline (experimental, not in Triton): `object_detection/` (`analyze_session`, fused per-hand labels `holding` | `empty` | `unknown`, optional `practical_trace`).

---

## 1. Goal

Kanvis has an existing **theft model**. When it fires on a chunk, many alarms are false positives. Today C3 uses **HAR v3** (hand approaches the body) as the follow-up filter.

Replace that follow-up with a **new host-side filter** that mixes:

1. **HAR v3** (required): there was a hand-to-body approach in the alarm chunk. Without it, the event is not concealment (the person may have put the item back on the shelf).
2. **HOI-DETR** (required): per-hand object state over the alarm chunk, and sometimes the **next** chunk.

The theft model stays the trigger. This filter does **not** detect theft by itself. It only reclassifies an already-fired candidate.

**Concealment (this phase):** a hand **had an object**, then that hand is **still visibly empty**. Where the object was hidden (pocket, jacket, bag) is a **later** filter and is **out of scope**.

---

## 2. Decisions already made

### 2.1 When it runs

- Only after the theft model has fired.
- Primary input is the **alarm chunk** (the chunk where the model fired): `poses_full.npy`, JPEGs under `frames/`, `frames_meta.json`, session parent files as HAR v3 already uses (`playback_poses.json`, `merged.npy`).
- Do **not** scan the whole session by default.

### 2.2 Sampling

| Sessions | Export rate | Typical 8 s chunk |
|----------|-------------|-------------------|
| Current | **3 fps** | ~24 frames |
| New (operator will raise export) | **6 fps** | ~48 frames |

The last chunk of a session is often **shorter than 8 s** → `N × fps` frames. The filter must read **`export_fps` from the chunk manifest**, not assume 24 or 48.

### 2.3 Next chunk (limited lookahead)

Default scope is the alarm chunk. Also read the **immediately following chunk** when it exists, for one purpose only:

- The alarm chunk **ended with a hand visibly empty** after having held an object, and we need to check that the object did **not** come back.

Rules:

- If the next chunk shows the object in hand again, **stop early** and emit **`false_positive`**. Do not scan the rest of that chunk.
- The product example of early stop is: object seen again **from about frame 8** of the next chunk (at 6 fps that is ~1.3 s). **Parameterize** this (`next_chunk_max_frames` or a time cap). Do not hard-code 8 unless the write-up justifies it in seconds and scales it for 3 fps vs 6 fps.
- If the alarm chunk ends with the person turned away (wrists not visible) but the **next** chunk shows wrists clearly and **empty**, that **is** tentative theft (see §2.5).
- If the next chunk is **not ready** yet, do not block forever. Emit a provisional result and document how C3 should **re-invoke** when `chunk_{N+1}` is ready (same pattern as HAR v3: one job per chunk path).

### 2.4 Body approach is mandatory for a theft verdict

- **No HAR v3 hand-to-body** in the alarm chunk → do **not** emit tentative theft.
- “Had object, then no object” **without** a body approach is treated as **not concealment** (typical: item returned to the shelf). Verdict: **`false_positive`** with an explicit reason (for example `no_body_approach`), not `tentative_theft`.
- HAR v3 is the approach signal. HAR legacy (`har/pocket_filter/`) is historical context, not a second required detector. The agent may **read** legacy only if v3 output is missing; it must not require both.

### 2.5 Hands are independent after an approach exists

- Body approach on **either** hand is enough to satisfy §2.4.
- HOI then scores **left and right separately**.
- The hand that approached the body **does not** have to be the hand that lost the object.
- Known risk (must be called out in the design, not silently “fixed”): approach on the left and a holding→empty transition on the right may be unrelated. Product choice for v1 is still **independent hands**.

### 2.6 Wrists not visible

- If wrists are not visible (person facing away, torso occlusion, blur, pocket-not-evaluated — HOI `unknown` / non-evaluable reasons) and we **never** get a later visible-empty confirmation, verdict is **`false_positive`** (a priori “not enough to call concealment”), reason such as `wrists_not_visible`.
- Exception (§2.3): alarm chunk goes back-facing mid-chunk, **next** chunk shows wrists and they are **visibly empty** after a prior holding phase → **`tentative_theft`**.
- If the next chunk shows the object again → **`false_positive`**.

### 2.7 Labels and confidence

Three verdicts:

| Verdict | Confidence field |
|---------|------------------|
| `false_positive` | required, in `[0, 1]` |
| `tentative_theft` | required, in `[0, 1]` |
| `indeterminate` | **omit** (no confidence index) |

Operating threshold (product):

- Emit **`false_positive`** when the FP confidence is **> 0.50**.
- Emit **`tentative_theft`** when the theft confidence is **> 0.50**.
- Otherwise **`indeterminate`** (do not suppress and do not confirm).

Intended meaning of the percentage (the agent must turn this into an explicit formula):

- Hands **never** held an object, or **still** hold an object, and HOI is sure at 0.90 → `false_positive` at about **0.90**.
- Held an object at about 0.90, **then** HAR v3 body approach, **then** the same story ends with hands **clearly visible and empty** at about 0.90 → `tentative_theft` at about **0.90**.

`tentative_theft` is the positive class of **this** filter. A later stash-location filter may upgrade it. Do not name the output `confirmed_theft`.

### 2.8 Where it runs

- **On the host**, started by **C3**, same style as today’s HAR v3 CLI (`python … chunk_dir`), not inside Triton.
- A later move into another container is out of scope.
- C3 passes the alarm `chunk_00N/` path (and the next chunk path when it wants lookahead). The process prints **one JSON document** on stdout.

### 2.9 Object identity

HOI-DETR does **not** track object identity. A `holding` after an `empty` may be a **different** item.

Product rule despite that:

- If a hand is visibly holding again in the next-chunk window, call **`false_positive`** (the “still / again carrying” branch).
- Do not build a re-identification model in this task.
- The design must **state this residual risk** in the JSON (`reason` / `limitations`), not hide it.

---

## 3. What “false positive” vs “tentative theft” means

Evaluate **per alarm**, using both hands independently, then combine (§6).

### 3.1 False positive (suppress the theft alarm)

Any of these, with confidence > 0.50:

1. **`never_held`**: in the alarm chunk, neither hand has a reliable `holding` phase (the person never had an object in hand in this chunk).
2. **`still_holding`**: a hand that held an object **still** holds it through the chunk (no transition to visible empty). Carrying an item is not concealment.
3. **`holding_returns_next_chunk`**: the alarm chunk looked like a drop, but the next chunk shows `holding` again inside the early-stop window.
4. **`no_body_approach`**: object state changed or not, but HAR v3 reports no hand-to-body approach. Not concealment.
5. **`wrists_not_visible`**: after the point where we would need to see an empty hand, wrists stay non-evaluable and the next chunk does not show visible empty hands.

### 3.2 Tentative theft (keep the alarm, this stage)

All of the following:

1. HAR v3 recorded a **hand-to-body** approach on the alarm chunk.
2. Some hand had a reliable **`holding`** phase.
3. Later, that hand (or, per §2.5, a hand — independent) is **`empty` while evaluable** (wrists visible, not `unknown`).
4. The next chunk, if consulted, does **not** bring `holding` back inside the early-stop window.
5. Combined confidence **> 0.50**.

Example the operator gave: about **7 frames** `holding`, then the rest of the chunk the hands stay visible and HOI says no object, and there was a body approach. At 3 fps, 7 frames ≈ 2.3 s; at 6 fps, 7 frames ≈ 1.2 s. The temporal rule must work for **both** rates (see §4).

### 3.3 Indeterminate

Use when evidence is missing or contradictory and confidence would be ≤ 0.50, for example:

- HOI failed (weights, timeout, no frames).
- Pose file missing.
- Too few evaluable frames to tell `never_held` from `still_holding` from a real transition.
- Next chunk is required to finish the decision (§2.3) and C3 has not passed it yet — prefer a **provisional** verdict plus `needs_next_chunk: true` over a silent guess. If that provisional confidence is ≤ 0.50, verdict is `indeterminate`.

---

## 4. Temporal rule — open choice (agent must pick and justify)

The retail **trace** used in offline HOI tests (`practical_trace`: 2 s of holding evidence to enter “carrying”, 3 s without holding to enter “empty”) is a **candidate**, not a requirement. Concealment inside an 8 s chunk can be shorter than 3 s, so a slow release can **miss** thefts or smear them into the next chunk.

The agent must choose **one** primary rule, document the others as rejected, and define parameters in **seconds** (converted to frames with `export_fps`).

| Option | Idea | Risk |
|--------|------|------|
| **A. Short frame runs** | K consecutive evaluable `holding` frames, then M consecutive evaluable `empty` frames. Scale K, M with fps so the **time** is stable (example hypothesis: ~1.0–1.5 s holding, ~0.5–1.0 s visible empty). | Flicker if K is 1 frame. |
| **B. Retail practical trace** | Reuse `object_detection` `practical_trace` (2 s on / 3 s off). | 3 s release is long for a hide gesture; 2 s confirm may miss a fast grab-and-stash. |
| **C. Hybrid 1 Hz, shorter hysteresis** | One evidence bit per second (`holding` if any evaluable holding frame in that second). Enter carrying after **1 s**, enter empty only on **visible empty** (not on `unknown`) after **1 s**. `unknown` does not count as empty. | Needs a clear “visible empty” vs “not seen” split. |
| **D. Alarm-window trace + next chunk** | Run B or C on the alarm chunk concatenated with the early-stop prefix of the next chunk. | Must not let the next chunk’s later seconds rewrite the alarm if early-stop already said “holding is back”. |

**Constraints the choice must respect:**

- `unknown` / occluded / back view is **not** “empty”.
- Visible `empty` is the only “no object” evidence for tentative theft.
- A return to `holding` in the next-chunk prefix forces `false_positive`.
- The same thresholds must be meaningful at **3 fps and 6 fps**.

Recommend in the design which option you adopt for v1 and which parameter set you would try first on a handful of labeled chunks (true hides vs shelf-returns vs “never held” vs “still carrying”).

---

## 5. Inputs and outputs

### 5.1 Inputs

| Input | Role |
|-------|------|
| Alarm `chunk_00N/` | Poses, JPEGs, manifest. Same layout as HAR v3. |
| Session parent | Playback / merged poses, as HAR v3. |
| Optional `chunk_00{N+1}/` | Lookahead only (§2.3). |
| Theft-model flag | Implicit: C3 only calls this filter when the model fired. The filter does not re-score the theft model. |

HOI needs **images** (existing pipeline in `object_detection/`). HAR v3 needs **poses + frames**. Do not assume Triton. Running HOI on every JPEG of an 8 s chunk at 6 fps (48 frames) is acceptable for v1 if it is what C3 already waits for; the design should state expected runtime and a way to subsample **only if** it preserves the second-level rule in §4.

### 5.2 Output JSON (contract to propose)

The agent must propose a stable schema. Minimum fields:

```json
{
  "chunk_id": "chunk_003",
  "filter": "theft_candidate_hoi_har_v3",
  "verdict": "tentative_theft",
  "confidence": 0.90,
  "reason": "holding_then_visible_empty",
  "needs_next_chunk": false,
  "export_fps": 6,
  "har_v3_body_approach": true,
  "hands": {
    "left": {"phases": ["holding", "empty"], "holding_confidence": 0.91, "empty_confidence": 0.88},
    "right": {"phases": ["empty"], "holding_confidence": 0.0, "empty_confidence": 0.80}
  },
  "limitations": ["hoi_does_not_track_object_identity"]
}
```

- `confidence` **absent** when `verdict` is `indeterminate`.
- `reason` is a stable enum covering §3.1 and §3.2 (not free text only).
- Include enough debug to compare with the Tk HOI viewer later (`practical_trace` or phase timestamps in seconds).

### 5.3 How C3 should apply it

| Verdict | Suggested C3 action |
|---------|---------------------|
| `false_positive` and confidence > 0.50 | Suppress / mark the theft alarm as FP. |
| `tentative_theft` and confidence > 0.50 | Keep the alarm as tentative concealment. Do not claim stash location. |
| `indeterminate` or `needs_next_chunk` | Leave the alarm as the theft model left it; re-run when the next chunk is ready if the flag is set. |

Exact persistence fields are C3’s choice; the filter’s job is the JSON above.

---

## 6. Combining two hands

Propose a deterministic combine rule. Suggested v1 (agent may replace it if they justify it):

1. If **any** hand satisfies tentative-theft (§3.2) and body approach exists → candidate `tentative_theft` with confidence = that hand’s confidence (if both, take the **max**).
2. Else if **all** evaluable hands satisfy a FP condition in §3.1, or the global reason is `no_body_approach` / `never_held` / `wrists_not_visible` → `false_positive` with confidence = the supporting HOI confidence (if both hands, document min vs max; **min** is stricter for “we are sure it is FP”).
3. Else `indeterminate`.

`still_holding` on one hand does **not** cancel a clear holding→visible-empty on the other hand (independent hands, §2.5).

---

## 7. Scenarios the design must list

For each scenario: verdict, reason, whether the next chunk is read, and what confidence is based on.

1. Theft model fires, **never** any `holding`, wrists mostly visible, HAR approach or not → `false_positive` / `never_held` (approach does not create an object).
2. **Holding the whole chunk**, approach or not → `false_positive` / `still_holding`.
3. Holding for a short prefix, then **visible empty**, **with** HAR v3 approach → `tentative_theft`.
4. Same as 3 **without** HAR v3 approach → `false_positive` / `no_body_approach` (shelf return).
5. Holding, then person **turns away** for the rest of the alarm chunk, no next chunk → `false_positive` / `wrists_not_visible` (or `indeterminate` + `needs_next_chunk` if C3 will retry; pick one and stick to it).
6. Same as 5, next chunk shows **visible empty** and no new holding in the prefix → `tentative_theft`.
7. Same as 5, next chunk shows **holding** inside the prefix → `false_positive` / `holding_returns_next_chunk` (early stop).
8. Approach on **left**, holding→empty on **right** only → `tentative_theft` (v1 product rule) with the limitation noted.
9. Both hands holding, only the right becomes visible empty, left still holding, approach present → `tentative_theft` (right). Left `still_holding` does not cancel.
10. Chunk shorter than the confirm window (last chunk, 1–2 s) → `indeterminate` if the temporal rule cannot fire; do not invent a theft.
11. **3 fps** (24 frames) and **6 fps** (48 frames) of the same gesture → same verdict.
12. Overlapping chunk boundaries (HAR v3 already warns about overlap): do not double-count the same hide as two thefts; state what is C3’s job vs the filter’s job.
13. Multiple people in frame: HOI testset skips multi-person clips. State the v1 rule (primary track only, same as HAR v3’s person, or `indeterminate`).
14. HOI process crash / missing weights → `indeterminate`, non-zero exit or a structured error field. Do not look like a confident FP.
15. Next chunk missing on disk vs “not recorded because session ended” → different from “not ready yet”.

---

## 8. Out of scope

- Stash location (pocket vs jacket vs bag vs cart).
- Training or replacing the theft model.
- Object re-identification / tracking the same instance across frames.
- Triton deployment, new container image, production GPU scheduling.
- Changing HAR v3’s own JSON for unrelated consumers.
- Raising camera export from 3 fps to 6 fps (operator does that for **new** sessions). The filter only **consumes** whichever rate the chunk has.

---

## 9. What the implementation agent should deliver

1. A short design note: chosen temporal option (§4), confidence formula, hand-combine rule (§6), next-chunk state machine (§2.3), and the scenario table (§7) filled in.
2. A CLI entry point C3 can run like `har_v3_report.py`, plus a JSON schema.
3. Unit tests with **synthetic** per-hand label timelines (no GPU) for scenarios 1–11.
4. One real-chunk dry run documented only if weights and a sample chunk are available; otherwise state that GPU HOI was not run.
5. Explicit parameters (seconds and confidence threshold 0.50) in one config block, not scattered constants.

Do not expand into the stash-location filter.
