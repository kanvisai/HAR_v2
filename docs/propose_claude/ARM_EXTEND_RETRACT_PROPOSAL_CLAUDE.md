# Arm Extend–Retract Detection for Retail Pose Analysis — Synthesis and Recommended Solution (Claude)

**Date:** 2026-11-29  
**Repository:** HAR_v2 / Kanvis  
**Audience:** team, reviewers and the implementation agent (Cursor). Self-contained: no chat context needed.  
**Inputs analysed:** master document `HAND_TO_BODY_Y_EXTEND_RETRACT_COMPLETO.md` + the proposals from Gemini, Grok and ChatGPT.  
**Status:** design + reference implementation (`arm_reach_fsm.py`, Appendix A), tested with 10 unit tests and a **synthetic** validation bench. I did **not** have any real Kanvis `.npy` file. Every number below marked *(synthetic)* comes from my simulator; every default threshold is a physically-motivated prior that must be calibrated on labelled Kanvis clips (§4, §6).

---

## 0. Executive summary

### 0.1 The recommendation

Replace the "episode-first" logic by a **causal, per-arm evidence → finite-state machine (FSM)** with these design decisions:

1. **Publish state, not episodes.** `EXTENDED_HOLD` is emitted as soon as the arm has been clearly extended for τ ≈ 0.4 s; the retraction is not needed. Closed episodes are assembled *afterwards* and only feed Layer B (all four documents agree on this).
2. **Measure the wrist in a torso-attached frame, from shoulder + wrist only.** The primary evidence is the *excursion of the wrist from its "hanging" anchor*, in torso lengths, multiplied by a soft "arm is unfolded" gate built from the elbow. The elbow is **optional** (this removes the frame-166 failure at its root) and the lateral Δx is **not** a gate (this makes vertical and oblique reaches visible).
3. **Scale = running median of torso length (3 s), not shoulder width.** Shoulder width collapses when the shopper turns toward the shelf, which is exactly when reaches happen.
4. **Dwell in seconds + amplitude + soft walking context.** Walking multiplies the entry threshold by up to 1.35; it never vetoes (a reach right after walking must still be detected). A closed-form argument (§3.6) gives the swing amplitude that would be needed to fool a 0.4 s dwell (≥ 1.5 L at a 1.1 s stride, against a measured walking p99.5 of ≤ 1.05 L).
5. **Gaps:** ≤ 0.12 s are bridged; longer ones turn the state into `UNKNOWN` (never `RETRACTED`) and the old state resumes if the arm is seen again within 1 s. A limb-length **plausibility gate** turns tracker glitches into gaps.
6. **Two outputs from one pass:** an online (causal) state for the live panel and a back-dated *refined* state for review and for IoU-style evaluation.

### 0.2 Headline results *(synthetic)*

Same clips for every detector. "Gemini" = the code of the attachment, **unmodified**. "v3-like" = my re-implementation of the §5 extension mask + 0.5 s consecutive dwell (may differ from the deployed code). Details in §5.

| Metric | **Proposed** | Gemini (as delivered) | Gemini + true walk mask | v3-like mask |
|---|---:|---:|---:|---:|
| False `HOLD` activations per person-minute, walking, nominal swing (24 min) | **0.00** | 27.8 | 1.4 | 41.5 |
| Same, vigorous swing (25–45°) | **0.08** | 66.8 | 18.9 | 43.1 |
| Recall on observable reaches (n = 240) | **0.94** | 0.61 | 0.61 | 0.82 |
| Temporal IoU of the hold, online (back-dated) | **0.62 (0.82)** | 0.37 | 0.39 | 0.31 |
| Spurious activations per reach clip | **0.00** | 0.88 | 0.10 | 3.39 |
| Hold intact after a 4–5-frame keypoint dropout (IoU) | **yes (0.74–0.75)** | no (0.48–0.51) | no | no (≈0.48) |
| Retraction detected | **94 %** | 55 % | 55 % | n/a |
| Median latency to `HOLD` (s) | 0.38 | 0.33 | 0.33 | 0.25 |

Zero events in 24 person-minutes only bounds the true rate below 0.125/min at 95 % (rule of three); see §6.4.

### 0.3 Verdict on the three proposals

* **ChatGPT** has the best *semantics and process* (UNKNOWN state, "never infer retraction from missing data", soft walking context, session-split evaluation, safety note) but is not yet an algorithm: unspecified bounds, six unvalidated weights.
* **Gemini** is the best *starting skeleton* (runnable, back-dated start, torso scale, relative exit) but its score has two measurable defects (a rest offset that depends on body yaw, §2.2) that cause constant chattering in oblique views.
* **Grok** is the most compact and its ideas are sound (baseline, periodicity as evidence), but it keeps `lateral_spread ≥ 0.18` as a mandatory gate and its pseudocode is incomplete.

This proposal = ChatGPT's semantics + Gemini's skeleton + new geometry (torso frame, elbow-optional excursion), timing analysis, plausibility gate and a tested implementation.

### 0.4 What is not proven, and the first three actions

Not proven: behaviour on real Kanvis poses (occlusions by shelves/baskets, left/right swaps, far persons, ceiling cameras). **Do first:** (1) audit the effective pose FPS and the clip-5 labels (§1.1, F6); (2) export `E(t)` etc. to CSV with the CLI and plot them over the label bands for clip 5 and `chunk_004` (§3.9); (3) label 8–12 clips with the 4-timestamp protocol of §6.1 and calibrate (§4.1).

---

## 1. Diagnosis: what is really wrong

### 1.1 Findings

**F1 — Episode-only publication (agreed by everyone).** The panel is fed by closed *extension + retraction* episodes, so no state exists while the arm is held out. Frame 159 of clip 5 lies inside a hold (mask TRUE on 122–163) that never became a published episode, because no valid retraction was found for it. This is an architectural defect, not a geometric one.

**F2 — The elbow is a hard dependency of the primary feature.** `lateral_spread = |x_W − x_E| / W_sh` is undefined when E is NaN, and the consecutive-run rule converts one NaN (frame 166) into a cut. An extended arm is visible from **shoulder, wrist and torso alone**; the elbow should reinforce, not condition.

**F3 — Shoulder-width normalisation is a view-dependent amplifier.** The numbers of §3.3 are only consistent with a strongly turned shopper: a forearm cannot be longer than ≈ 0.51 torso lengths (L) (Drillis–Contini proportions), so `|Δx(W,E)| / W_sh = 1.04` implies `W_sh ≤ 0.51 L / 1.04 ≈ 0.49 L`, whereas a frontal biacromial width is ≈ 0.90 L ⇒ a yaw of ≳ 55–60° toward the shelf. In that regime every lateral quantity is inflated ≥ 2× with respect to a frontal view, so the 0.18 threshold means different things at different yaws. *(Back-of-envelope; holds if standard proportions and the forearm roughly in the image plane.)*

**F4 — As written in §5, the extension mask is effectively a one-feature rule.** `extend = lateral ≥ 0.18 ∧ (axis ≥ 0.88·0.38 ∨ elbow ≥ 118°)`. §3.2 states that a resting arm has an elbow of ≈ 160°, so the OR is almost always true and `axis` plays no role. (Check the code: if it implements §5 literally, the mask reduces to `lateral_spread ≥ 0.18`.) And `|Δx|` cannot see reaches whose forearm is vertical (up/down shelves).

**F5 — Run-length logic has no gap tolerance** (agreed). One missing keypoint splits a run (frames 163 | 167).

**F6 — Two inconsistencies in the master document that must be resolved before calibrating on clip 5.**
 (a) *Time base.* Frame 159 is "00:13.25 at 12 Hz" in §3.3 but the forensic uses "poses at 24 Hz" (6.6 s). All dwell windows are in seconds; if the effective FPS of `merged.npy` is 12 and the code assumes 24 (or vice-versa) every dwell is off by 2×. Read FPS from `meta.json`/timestamps and assert uniform sampling.
 (b) *Labels vs mask.* The mask is TRUE on 122–163 (§3.3), i.e. during the *walk → stop* transition (walk 65–125, stop 125–135) while the human extension label starts at ≈ 165. Either the arm was already raised from ≈ 122 (label too late), or 122–125 is gait swing and 135–163 an approach with a raised arm. Plot `E(t)` over the label bands before using clip 5 as ground truth.

**F7 — Physical limits of 2D with 8 keypoints** (agreed, §1.2).

### 1.2 What a 2D, 8-keypoint skeleton can and cannot observe

| Situation | What the skeleton shows | Observable? |
|---|---|---|
| Lateral / upward reach, arm roughly in the image plane | wrist far from hanging position (excursion ≳ 1 L) | **yes** |
| Oblique forward-lateral reach | excursion 0.8–1.5 L | yes |
| Reach toward / away from the camera | foreshortened arm; wrist may only *rise* | weak (recall 0.35–0.78 in the bench) |
| Low-shelf reach (arm 30–50° from vertical) | excursion 0.6–0.9 L ≈ vigorous arm swing | **marginal** (recall 1.0 / 0.5 / 0.0 at yaw 0° / 45° / 80°) |
| Pushing a cart, big gestures | arm(s) extended forward/sideways | **not separable by pose alone** (needs context; §3.4 adds a bilateral flag) |
| Phone to ear, hand to chest | large excursion but folded elbow | rejected by the unfold gate |
| Hand to pocket | small excursion (≈ 0.3 L) | rejected |

---

## 2. Review of the three proposals

### 2.1 What all of them agree on (adopted)

Online FSM with `REST → EXTENDING → EXTENDED_HOLD → RETRACTING → RETRACTED`; hysteresis; dwell in seconds converted with the real FPS; short-gap tolerance (≤ 2–3 frames); separation of Layer A (interaction) from Layer B (risk); human-annotated intervals; metrics = temporal IoU, latency, FP/min; O(T), deterministic.

### 2.2 Gemini

**Keep:** stabilised torso scale; runnable code; back-dated `t_extend_start`; peak-relative retraction; threshold uplift when walking; CSV export of `s_t, a_t, r_t, E(t)`; the three targets (IoU ≥ 0.65, latency, < 0.5 FP/min).

**Defects found** (each one is checked against its code):

| # | Defect | Evidence |
|---|---|---|
| G1 | `L = max(L_torso, 1.6·W_sh)`: the shoulder term binds in frontal view and the torso term in profile ⇒ a ×1.4–1.6 **scale jump when the person turns**, contradicting "without scale discontinuities". | With `1.6` the median resting `E` is 0.14 / 0.21 / 0.23 at yaw 0° / 45° / 90°; with a continuous scale (0.9) it is 0.25 / 0.23 / 0.23. |
| G2 | The radial term `0.20·max(0, r_t − 0.55)` is **not zero at rest** (≈ +0.10). Together with G1 the resting score sits on `θ_low = 0.20` and its p99.5 touches `θ_high = 0.32` while the person merely *stands* in oblique views (0.32–0.34). The hysteresis band is gone. | Removing the term: rest median 0.09–0.11, view-independent. Consequence: 24–146 activations/min while walking at yaw 45–90° (chattering); pooled over all yaws 28 (nominal swing) and 67 (vigorous); 1.4 and 19 even with the true walk mask. |
| G3 | Wrist speed `v_t` and antiphase correlation are defined in §1 but **never used** in the code; walking enters only through an external mask. | code reading |
| G4 | The `τ_ext = 0.45 s` justification ("half-cycle 0.30–0.35 s") is off: arm swing is at stride frequency (≈ 1 Hz), so a lobe of the excursion lasts ≈ 0.5 s. What a dwell buys is a *relation between swing amplitude and period*, not a fixed rejection (§3.6). | closed form |
| G5 | Counters keep advancing through bridged frames; a gap > `G_max` resets to `REST` (no `UNKNOWN`) and the hold is lost until a new 0.45 s dwell. | IoU 0.48–0.51 vs 0.74–0.75 for 4–5-frame dropouts |
| G6 | Exit threshold uses `E_peak` (a maximum): one noisy spike raises it for the whole hold. A median/EMA level is robust. | code reading |
| G7 | "E ≈ 0.55 at frame 159" is computed from re-normalised memory, not from data. | — |
| G8 | Reaches whose direction is mostly in depth are missed: median `E` during a lateral hold is 0.47 / 0.61 / 0.28 at yaw 0° / 45° / 80° against `θ_high = 0.32`; forward-lateral reaches at yaw 0° are never detected (recall 0.00). | recall 0.61 overall; retraction 55 % |

### 2.3 Grok

**Keep:** the compact formal definition; baseline from `REST`; periodicity as *evidence*; the "gap robustness" metric (synthetic 1–2-frame dropouts); the mapping table requirement → mechanism.

**Defects:**

| # | Defect |
|---|---|
| K1 | `lateral_spread ≥ 0.18` is kept as a **mandatory AND-gate** in `REST → EXTENDING` (same view-dependent feature criticised in F3/F4); blind to vertical reaches. |
| K2 | Pseudocode is incomplete (`…` in `RETRACTING`; `RETRACTED → REST` unspecified); baseline = median of `E` over `REST`, with `REST` defined by `E` (circular). |
| K3 | Retraction needs `E < θ_low` for 0.5 s **and** lateral/axis conditions: slow, and again lateral-only. |
| K4 | Autocorrelation over 1.5–2 s used as a hard veto ("forced to remain in REST") suppresses a legitimate reach that follows walking within the same window, and needs ≥ 3 swing cycles to be reliable. |
| K5 | `θ_high = 0.45–0.55` on a sum whose terms use different normalisations; "frame 159 already emits HOLD" is asserted, not computed. |

### 2.4 ChatGPT

**Keep (most of it):** `UNKNOWN` state; "do **not** infer `RETRACTED` from missing landmarks"; soft walking penalty instead of a veto; separate pose / state / context confidence; baseline updated only in confident `REST`; body-relative frame; per-frame + event schema; event-level evaluation, session/camera splits, ablation order, safety note.

**Defects:**

| # | Defect |
|---|---|
| C1 | Not yet an algorithm: `g(x; a, b)` bounds unspecified, six weights admitted as "experimental", thresholds (0.65 / 0.40) not tied to units; the pseudocode is a call skeleton. |
| C2 | `F_lat`, `F_long` are projections of the **forearm** (W − E): the elbow dependence (F2) comes back; a weighted sum lets one feature compensate another; baseline-relative terms need `REST` samples (a shopper who never rests has none). |
| C3 | Dwell ranges (0.10–0.20 s for `REST → EXTENDING`) are within pose noise ⇒ flicker; no rule links them. |
| C4 | The walking penalty `λ·W_t` leaves `W_t` unspecified. |

### 2.5 Decision matrix

| Decision | Master doc (v3) | Gemini | Grok | ChatGPT | **This proposal** |
|---|---|---|---|---|---|
| What the UI reads | closed episodes | online state | online state | online state | online state + refined state |
| Primary evidence | `\|Δx(W,E)\|`/shoulder width | 3-term sum (s, a, r) | lateral + axis + extent | 6-term sum | **excursion from hanging anchor (S, W only) × unfold gate** |
| Scale | shoulder width | `max(torso, 1.6·W_sh)` EMA | shoulder width / torso | "robust" (unspecified) | **3 s running median of torso length** |
| Needs elbow | yes | yes | yes | yes (forearm terms) | **no (optional gate)** |
| Lateral Δx as gate | yes | no | **yes** | no | no |
| Short gaps | none | LOCF, counters advance | hold-last, ≤ 2 | interpolate, ≤ 2 | LOCF ≤ max(2, 0.12 s) |
| Long gaps | cut | reset to REST | reset | `UNKNOWN` | **`UNKNOWN`, resume ≤ 1 s, then truncate** |
| Glitch handling | – | – | 3-frame median | "plausibility" (unspecified) | **limb-length upper bounds + 3-frame median** |
| Walking | dwell only | ×1.35 thresholds (external mask) | hard veto (autocorr) | soft penalty | **soft ×(1 + 0.35·g), g from hip speed or external prob.** |
| Retraction | pocket-distance tuck | peak-relative, 0.35 s | `E < θ_low` 0.5 s + lateral | decreasing evidence + dwell | **level-relative exit (0.6·H) + `E < θ_low` 0.3 s** |
| Output for Layer B | episodes | `(EXTEND_START, RETRACT_END)` | episodes | episode JSON | **episode descriptor (§3.7)** |

---

## 3. Recommended solution

### 3.1 Pipeline

```
poses (T,8,2|3)
  │  conf < 0.5 → NaN ;  x ← x · aspect
  ▼
TorsoTracker ── L  = median of ‖mid-hip − mid-shoulder‖ over the last 3 s
              ── v̂  = unit spine axis (shoulders → hips),  ĥ = rot90(v̂)
              ── gait ∈ [0,1] from hip-centre speed (torso lengths / s)
  ▼  per arm, causal
plausibility gate: |S−E|/L, |W−E|/L, |W−S|/L above upper bounds → E / W := NaN
  ▼
p   = (W − S) / L ;   p_v = p·v̂ ,  p_h = |p·ĥ|
D   = ‖(p_v − a , p_h)‖                 a = 1.10  (hanging anchor)
g_u = clip((ρ − 0.55)/(0.80 − 0.55), 0, 1),  ρ = |W−S| / (|S−E| + |E−W|)   (g_u := last value if E missing)
E(t)= median₃( D · g_u )
  ▼
FSM:  REST → EXTENDING → EXTENDED_HOLD → RETRACTING → RETRACTED → REST      (+ UNKNOWN)
  ▼
state_online[t] · state_refined[t] · events · episode descriptors · CSV
```

### 3.2 Time base and validity

* All time constants are in seconds: `N(τ) = max(1, ceil(τ·fps))`. Use **timestamps** if available; otherwise the *effective* FPS read from metadata, never a hard-coded 24. Assert uniform sampling.
* `x' = x · (W/H)` before any geometry (pass `aspect = 1` if x and y are already isotropic).
* Keypoints with `conf < 0.5` become NaN. A frame is **valid for an arm** if `S`, `W` and the scale `L` are valid. The elbow is not required.

### 3.3 Geometry and evidence

**Torso frame.** `m_S`, `m_H` = mid-shoulder, mid-hip (if only one side is available, use the ipsilateral `S→H`). `v̂ = (m_H − m_S)/‖·‖` (pointing "down" the spine), `ĥ ⟂ v̂`. If the torso is missing for a few frames the last `v̂` is reused.

**Scale.** `L(t)` = median of the valid `‖m_H − m_S‖` over the last 3 s. Why: it does not collapse in yaw (unlike `W_sh`), and it is immune to the transient shrink of the projected torso when the shopper bends toward a low shelf (which would inflate every normalised length). `κ·W_sh` (κ ≈ 1.2) is used only for the first frames of a track when no torso sample exists, and is never mixed with the median.

**Wrist in shoulder-centred torso coordinates.** `p = (W − S)/L`, `p_v = p·v̂` (down the spine), `p_h = |p·ĥ|` (sideways; unsigned, so cross-body reaches count and the sign ambiguity in profile is irrelevant).

**Hanging anchor and excursion.** A hanging arm has `p ≈ (a, 0)` with `a = (0.186 + 0.146)H / 0.288H ≈ 1.15` (Drillis–Contini ratios: upper arm 0.186 H, forearm 0.146 H, shoulder-to-hip 0.288 H), slightly less with a relaxed elbow ⇒ `a = 1.10`. These ratios are population averages that vary widely between individuals, so `a` is a prior to be calibrated (§4.1), not a constant. The **excursion** `D = ‖(p_v − a, p_h)‖` is ≈ 0.15 at rest (p99.5 ≤ 0.32 in the bench) and, for a straight arm at angle Θ from the spine, `D = 2a·sin(Θ/2)`:

| Θ (arm vs spine) | 20° | 30° | 45° | 60° | 90° | 135° |
|---|---:|---:|---:|---:|---:|---:|
| D (L) | 0.38 | 0.57 | 0.84 | 1.10 | 1.56 | 2.03 |

`D` is a **single continuous quantity that covers lateral, upward and downward reaches** (the wrist leaves the anchor in any direction), and it is anchor-relative, so it is ≈ 0 at rest regardless of view (Gemini's score is not; §2.2 G2).

**Unfold gate.** `ρ = |W−S|/(|S−E|+|E−W|)` ∈ [0,1] (for equal segments `ρ = sin(θ_elbow/2)`: 0.55 ↔ 67°, 0.80 ↔ 106°). `g_u = clip((ρ − 0.55)/(0.80 − 0.55), 0, 1)`. It removes *folded* arms (phone to ear, hand to chest), which have a large `D` but are not extended. It is a **soft gate, not a threshold on the elbow angle** (a reach with a 100° elbow keeps `g_u ≈ 0.8`). If the elbow is missing the last `g_u` is kept.

**Evidence.** `E_raw = D·g_u`; `E(t)` = causal median of the last 3 `E_raw` (kills isolated jumps, 1-frame lag).

**Plausibility gate (tracker glitches).** Before the features, an elbow is dropped if `|S−E|/L > max(0.95, 1.35·P90 of its recent history)`, and a wrist if `|W−S|/L > 1.6` or `|W−E|/L > max(0.80, 1.35·P90 recent)`. Only **upper** bounds are used (genuine foreshortening legitimately shrinks a limb). A dropped sample behaves like a missing one (§3.5).

Typical values of the evidence in torso lengths *(synthetic, p50 / p99.5)*:

| Situation | yaw 0° | yaw 45° | yaw 90° |
|---|---|---|---|
| Standing (rest) | 0.15 / 0.27 | 0.13 / 0.32 | 0.15 / 0.28 |
| Walking, nominal swing (10–30°) | 0.16 / 0.31 | 0.23 / 0.66 | 0.27 / 0.80 |
| Walking, vigorous swing (25–45°) | 0.18 / 0.48 | 0.36 / 0.86 | 0.47 / 1.05 |
| Lateral reach, hold (yaw 80° in the last column) | 1.49 / 1.64 | 1.42 / 1.58 | 1.12 / 1.30 |

Note that in profile a vigorous swing peaks at ≈ 0.8–1.05 L, **above** `θ_enter = 0.75`: amplitude alone does not separate walking from reaching there; dwell and the walking context do (§3.4, §3.6). On the other hand a real reach lies at 1.1–1.6 L.

### 3.4 Context: walking, bilateral extension

* **Walking evidence** `g ∈ [0,1]`: hip-centre (or shoulder-centre) speed over 0.25 s in L/s, mapped linearly from 0.4 to 1.2 L/s, EMA 0.3. The entry threshold becomes `θ_hi = θ_enter·(1 + 0.35·g)` (0.75 → 1.01 when walking). If a legacy walk probability is available (`har_actions/detect.py`), pass it instead of `g`. Soft, never a veto.
  *Known blind spot:* walking straight toward/away from the camera gives `g ≈ 0` (almost no image translation); there the arm swing is also foreshortened in the image, and amplitude + dwell must suffice (the bench has such cases at yaw 0°).
* **Bilateral flag** (annotation only): both arms in `EXTENDED_HOLD` (or `UNKNOWN`-inside-hold) simultaneously ≥ 0.5 s. Typical of pushing a cart; unilateral shelf reaches almost never. *(Synthetic: cart clips flagged 100 %, unilateral reaches 0 %.)* Layer B should down-weight these, not the detector.

### 3.5 Finite-state machine

`θ_lo = 0.45` (= 0.6·`θ_enter`), `N_exit = max(2, ceil(0.12·fps))`, `H` = hold level (median of `E` over the confirm window, then EMA with τ = 0.5 s while `E` ≥ exit threshold).

| From | To | Condition |
|---|---|---|
| `REST`, `RETRACTED` | `EXTENDING` | `E ≥ θ_hi` (a new reach is accepted immediately in `RETRACTED`) |
| `EXTENDING` | `EXTENDED_HOLD` | elapsed ≥ τ_ext (0.40 s) **and** ≥ 70 % of the last τ_ext frames have `E ≥ θ_hi` **and** `E ≥ θ_lo` now |
| `EXTENDING` | `REST` | `E < θ_lo` for ≥ `N_exit` frames, or no confirmation within 3·τ_ext |
| `EXTENDED_HOLD` | `RETRACTING` | `E < max(θ_lo, 0.6·H)` for ≥ `N_exit` frames |
| `RETRACTING` | `EXTENDED_HOLD` | `E ≥ max(θ_hi, 0.85·H)` for ≥ `N_exit` frames (re-grasp) |
| `RETRACTING` | `RETRACTED` | `E < θ_lo` for ≥ τ_ret (0.30 s) |
| `RETRACTING` | `RETRACTED(partial)` or `EXTENDED_HOLD` | after 1.5 s: `E < θ_hi` → partial retraction; otherwise a new, lower hold |
| `RETRACTED` | `REST` | after τ_rest (0.25 s) with `E < θ_hi` |
| `EXTENDED_HOLD`, `RETRACTING` | `UNKNOWN` | invalid frames beyond the bridge length |
| `UNKNOWN` | previous state | valid frame again within 1.0 s (event `RESUMED`) |
| `UNKNOWN` | `REST` | gap > 1.0 s (episode closed as `truncated`) |

Gap rules: an invalid frame (NaN, `conf < 0.5`, or rejected by the plausibility gate) is **bridged** (last `E` repeated, counters keep running, frame flagged `imputed`) up to `max(2, ceil(0.12·fps))` consecutive frames (2 frames at 12 Hz, 3 at 24 Hz). **Retraction is never inferred from missing data.** An unconfirmed `EXTENDING` is dropped by a long gap.

Pseudocode of one arm and one frame (full code in Appendix A):

```
tor = torso.update(P[t])                              # L, v̂, ĥ, gait
(E, W) = plausible(S, E, W, L)                        # glitch → NaN
if S, W, L valid:
    gap = 0 ;  p = (W − S)/L ;  D = hypot(p·v̂ − a, |p·ĥ|)
    g_u = clip((ρ − ρ_lo)/(ρ_hi − ρ_lo), 0, 1)  if E valid else g_u_prev
    Ef = median3(D · g_u) ;  if state == UNKNOWN: state = prev_state
else:
    gap += 1
    if gap ≤ G_bridge: Ef = Ef_prev (imputed)
    else: on_long_gap(); emit state; continue
θ_hi = θ_enter · (1 + 0.35·gait) ;  θ_lo = 0.45
transition(state, Ef, θ_hi, θ_lo)                     # table above
emit state_online[t]
```

### 3.6 What swing amplitude can fool the dwell (closed form)

Model the excursion of a swinging arm as `E(t) = A·|sin(2πt/T_s)|`, with `T_s` the stride period (≈ 1.0–1.25 s; `|·|` because a backward and a forward swing both leave the anchor). Per lobe the time above `θ` is `(T_s/π)·arccos(θ/A)`. A **strict** dwell τ above `θ` is only possible if `θ / A ≤ cos(π·τ / T_s)`. The FSM uses a slightly relaxed rule so that jitter does not reset it (≥ 70 % of the τ window above `θ_hi`, and no two consecutive frames below `θ_lo`); solving that rule numerically gives the minimum swing amplitude that would be confirmed as a hold (τ = 0.40 s, `θ_lo = 0.45`):

| Stride period `T_s` | strict dwell, θ = 0.75 | **actual rule**, standing (`θ_hi` = 0.75) | **actual rule**, walking (`θ_hi` = 1.01) |
|---:|---:|---:|---:|
| 0.9 s | 4.3 L | 3.5 L | 4.2 L |
| 1.0 s | 2.4 L | 2.0 L | 2.4 L |
| 1.1 s | 1.8 L | 1.5 L | 1.8 L |
| 1.25 s | 1.4 L | 1.1 L | 1.4 L |
| 1.5 s | 1.1 L | 0.9 L | 1.2 L |

The measured p99.5 of the walking excursion is 0.3–1.05 L (§3.3), so ordinary gait (`T_s` ≈ 1.0–1.1 s) is rejected with a margin of ×1.4–1.9, and the walking uplift is what keeps the margin at ×1.3 for slower strides (1.25 s) with vigorous profile swing. For `T_s` ≥ 1.5 s (strolling) and a vigorous profile swing the margin is ≈ 1 even with the uplift: that is the residual risk, and the reason why `θ_enter` should not go below 0.6 L and the sweep of §4.2 must be repeated on real data. (For a strict 0.45 s dwell, Gemini's value, the same formula gives 2.7 L at `T_s` = 1.1 s and *no* amplitude at `T_s` ≤ 0.9 s; so its dwell is fine — **its failures come from the score, not from the dwell**, G1/G2.)

### 3.7 Outputs

**Per frame and arm** (`state_online`, `state_refined`, `E`, `D`, `g_u`, `p_v`, `p_h`, `Θ`, `imputed`, `θ_hi used`, `L`, `gait`) — exported by the CLI (`python arm_reach_fsm.py poses.npy --fps F --csv out.csv`), which is also the calibration input (§4.1).

**Events:** `EXTENDED_HOLD` (confirmed at `t`, with `extend_start` and `t_cross`), `RETRACTING`, `RETRACTED(partial?)`, `REEXTENDED`, `STATE_UNKNOWN`, `RESUMED`, `EPISODE_TRUNCATED`.

**Episode descriptor** (created when the hold is confirmed, closed on retraction/truncation) — this is what Layer B / HTB fusion should consume, instead of a binary "extended" label:

```json
{
  "arm": "right",
  "extend_start": 124,      // last frame before the crossing where E < θ_lo (movement onset)
  "t_cross": 125,           // first frame with E ≥ θ_hi (arm clearly away from rest)
  "confirm": 134,           // online EXTENDED_HOLD emission
  "hold_end": 180,          // first frame of the retraction
  "retract_end": 183,       // first frame with E < θ_lo (confirmed at retract_confirm)
  "retract_confirm": 190,
  "peak": 1.58,             // E (torso lengths)
  "theta_peak": 97.3,       // arm angle from the spine at the peak (reach direction)
  "pv_peak": -0.13, "ph_peak": 1.03,
  "end_pv": 1.02, "end_ph": 0.20,   // wrist position at the end of the retraction, torso frame
  "partial": false, "truncated": false
}
```

Recommended extra Layer B features to add in the integration (P2): hold duration, retraction duration and peak speed `max|dE/dt|`, minimum wrist-to-hip distance during the retraction (pocket-zone evidence), mean `gait` in the 1 s before `extend_start`, bilateral flag, fraction of imputed frames, whether the cycle was truncated. Layer B must treat all of these as **movement descriptors, not as proof of intent**.

### 3.8 Back-dated (refined) state and optional HSMM

`state_refined` (non-causal, cheap): `[extend_start, t_cross)` → `EXTENDING`, `[t_cross, hold_end)` → `EXTENDED_HOLD`, `[hold_end, retract_end)` → `RETRACTING`. It leaves the online output untouched; use it for review and for IoU against human intervals. *(Synthetic: IoU 0.62 online → 0.82 refined.)*

Once ≥ 200 labelled episodes exist, the same `E(t)` (plus `g_u`, `gait`) can feed an **explicit-duration HMM (HSMM)**: 5 states, minimum durations as duration model, Gaussian emissions on `log E`, missing frames emit an uninformative likelihood; forward filtering = online, Viterbi = offline, O(T·K²) with K = 5. It is the principled generalisation of the rule FSM, but it should come **after** the rule baseline passes §6.5 (Kanvis doctrine: auditable first).

### 3.9 What to expect and check on clip 5

1. Plot `E(t)` with the label bands (and `θ_hi`, `θ_lo`, `gait`). Resolve F6(b) first.
2. During walking (65–125) there must be no `HOLD`.
3. If `E ≥ θ_hi` holds continuously from ≈ 122–135 on, `EXTENDED_HOLD` appears ≈ 0.4 s after the crossing, i.e. **before frame 159** if the arm was already out at ≈ 135 — the visible-arm-but-no-label case of §3.3 disappears because the panel reads the state.
4. The NaN elbow at 166 changes nothing (the elbow is optional); a wrist gap > 3 frames gives `UNKNOWN`, not a split.
5. `RETRACTING/RETRACTED` after ≈ 205; the descriptor gives `end_pv, end_ph` for Layer B.

---

## 4. Parameters and calibration

### 4.1 Default parameters (all distances in torso lengths L)

| Parameter | Default | Meaning / rationale | How to calibrate |
|---|---|---|---|
| `fps` | metadata | effective pose rate | read from meta/timestamps |
| `aspect` | 16/9 | width / height | 1.0 if x, y already isotropic |
| `conf_min` | 0.5 | below → NaN | existing |
| `tau_ext` | 0.40 s | product hold is 0.5–2 s; §3.6 | ≤ 0.8 × p10 of labelled hold durations |
| `tau_exit` | 0.12 s (≥ 2 fr.) | exit / abort dwell | — |
| `tau_ret`, `tau_rest` | 0.30 s, 0.25 s | retraction / rest confirmation | labelled retraction durations |
| `tau_ret_max` | 1.5 s | forced decision in `RETRACTING` | — |
| `tau_gap_bridge` | 0.12 s (≥ 2 fr.) | LOCF bridge | gap histogram of real poses |
| `tau_gap_resume` | 1.0 s | `UNKNOWN` → resume or truncate | — |
| `tau_scale` | 3 s | window of the torso-length median | — |
| `th_enter` (θ_hi) | 0.75 | entry threshold | run the §4.2 sweep with the **full FSM** (dwell + walking uplift) on labelled data: lowest value ≥ 0.6 that meets the walking-FP target while keeping hold recall; never judge it from the raw `E` percentiles alone |
| `th_exit` (θ_lo) | 0.45 | = 0.6·θ_enter | — |
| `exit_frac`, `reext_frac`, `hi_frac` | 0.60, 0.85, 0.70 | level-relative exit, re-grasp, fraction above θ_hi | — |
| `anchor_v` (a) | 1.10 | hanging wrist–shoulder distance / L | median of `p_v` over resting frames |
| `rho_lo`, `rho_hi` | 0.55, 0.80 | unfold gate | p5/p25 of `ρ` over labelled hold frames |
| `kappa` | 1.2 | torso / shoulder width (frontal) | median `‖m_H − m_S‖ / W_sh` over the top-quartile `W_sh` frames |
| `gait_v_lo`, `gait_v_hi`, `gait_gain` | 0.4, 1.2 L/s, 0.35 | walking context | smallest gain meeting the walking FP target |
| plausibility | 1.6, 0.95, 0.80, ×1.35 | max reach, upper-arm floor, forearm floor, margin on P90 | from limb-length histograms |
| `tau_bilateral` | 0.5 s | cart flag | — |

### 4.2 Sensitivity of the entry threshold *(synthetic)*

`θ_exit = 0.6·θ_enter`; "walk" = HOLD activations per person-minute; "low" = low-shelf reach (yaw 0°/45° only).

| θ_enter / gait gain | walk FP nominal | walk FP vigorous | recall lateral | up | low | fwd-lateral | IoU | spurious/clip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 / 0.9 | 0.04 | 4.75 | 1.00 | 1.00 | 0.78 | 1.00 | 0.66 | 0.00 |
| 0.60 / 0.6 | 0.00 | 2.50 | 1.00 | 1.00 | 0.75 | 1.00 | 0.65 | 0.00 |
| **0.75 / 0.35 (default)** | **0.00** | **0.08** | 1.00 | 1.00 | 0.75 | 1.00 | 0.62 | 0.00 |
| 0.90 / 0.2 | 0.00 | 0.00 | 1.00 | 1.00 | 0.10 | 0.93 | 0.59 | 0.00 |
| 1.10 / 0.0 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.67 | 0.50 | 0.00 |

Reading: there is a broad plateau; the cost of a high threshold is the loss of **low-shelf reaches** (excursion 0.6–0.9 L), the cost of a low one is vigorous swing. If low shelves matter for the product, add a second tier (lower entry threshold only when `gait ≈ 0` and the wrist is stationary), calibrated on real data.

---

## 5. Validation so far (synthetic bench)

### 5.1 Bench design (and why it is only a logic test)

* **Body:** torso length 1; upper arm 0.65, forearm 0.51, half shoulder width 0.45, half hip width 0.32; orthographic projection with body yaw 0° / 45° / 80–90°; 12 and 24 Hz.
* **Walking:** stride period 0.95–1.25 s, arm amplitude 10–30° (nominal) or 25–45° (vigorous), antiphase arms, forward elbow flexion 15–30°, translation 2.0–2.8 L/s along the facing direction ±25°, scale change toward/away from the camera.
* **Reaches:** lateral, forward-lateral, up, low (45°), forward/depth; ramp 0.35–0.6 s, hold 0.8–2.0 s with manipulation jitter, return 0.35–0.6 s; half of them right after 3 s of walking.
* **Noise:** AR(1) jitter σ = 2–5 % L (stress: up to 12 %), 0.4 % outliers of 0.25–0.6 L, random dropouts (elbow/wrist 1.2 %/frame start, others 0.4 %, 1–5 frames), tracker glitches (wrist/elbow displaced 0.5–1.1 L for 0.15–0.45 s).
* **Ground truth:** "extended" = reach weight ≥ 0.7. A reach is **observable** if the wrist moves ≥ 0.8 L relative to its shoulder *in the image* (independent of my features).
* **Scale:** 24 person-minutes of walking per detector and condition; 360 reaches (240 observable).
* **Caveats:** the simulator and the detector share anthropometric priors; no occlusion, no left/right swaps, no handheld products, no ceiling-camera perspective. Absolute numbers are optimistic. What the bench *does* establish are structural properties of the formulas (view dependence, gap handling, scale collapse) and relative differences.

### 5.2 Results

**Walking (HOLD activations per person-minute, both arms pooled, 24 person-min per row).**

| Detector | nominal swing: all | yaw 0° | yaw 45° | yaw 90° | vigorous swing: all | yaw 45° | yaw 90° |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Proposed** | **0.00** | 0.00 | 0.00 | 0.00 | **0.08** | 0.00 | 0.25 |
| Gemini | 27.8 | 0.00 | 24.0 | 59.4 | 66.8 | 54.6 | 145.9 |
| Gemini + true walk mask | 1.4 | 0.00 | 0.00 | 4.3 | 18.9 | 0.00 | 56.8 |
| v3-like mask | 41.5 | 0.00 | 44.6 | 80.0 | 43.1 | 51.9 | 77.5 |

Gemini's counts include chattering (re-entry into `HOLD`), not a long false hold.

**Reaches (observable, n = 240).**

| Detector | recall | latency med. | IoU | fragmented | spurious/clip | retraction found |
|---|---:|---:|---:|---:|---:|---:|
| **Proposed** | **0.94** | 0.38 s | 0.62 | 2.5 % | **0.00** | **94 %** |
| Gemini | 0.61 | 0.33 s | 0.37 | 2.9 % | 0.88 | 55 % |
| Gemini + true walk mask | 0.61 | 0.33 s | 0.39 | 2.9 % | 0.10 | 55 % |
| v3-like mask | 0.82 | 0.25 s | 0.31 | 26.2 % | 3.39 | n/a |

By yaw (recall / IoU / spurious per clip): proposed 0.84/0.53/0.00 (0°), 1.00/0.69/0.00 (45°), 0.97/0.65/0.00 (80°); Gemini 0.46/0.27/0.00, 0.72/0.45/0.74, 0.64/0.38/1.90; v3-like 0.68/0.32/0.00, 0.82/0.36/2.54, 0.95/0.24/7.62.
By kind, proposed recall: lateral 0.97, forward-lateral 1.00, up 1.00, forward/depth 0.78 (0.35 at yaw 0°), low 0.50 (1.0 / 0.5 / 0.0 at yaw 0° / 45° / 80°). Latency: 0.42 s (p90 0.63) at 12 Hz, 0.38 s (p90 0.50) at 24 Hz. Reaches right after walking: recall 0.93 vs 0.95 from standing, 0 spurious.

**Forced dropouts in the middle of a 1.6 s hold (yaw 0°, 24 Hz, 30 clips per cell).** Cell = *fragmented %* / *IoU*.

| Detector | elbow 1 fr. | elbow 2 fr. | wrist 2 fr. | wrist 4 fr. | elbow 5 fr. |
|---|---|---|---|---|---|
| **Proposed** | 0 / 0.76 | 0 / 0.76 | 0 / 0.75 | 0 / 0.74 | 0 / 0.75 |
| Gemini | 0 / 0.74 | 0 / 0.74 | 0 / 0.73 | **100 / 0.51** | **100 / 0.48** |
| v3-like mask | 100 / 0.53 | 100 / 0.53 | 100 / 0.52 | 100 / 0.49 | 100 / 0.47 |

(Proposed: fragmentation counts `HOLD ∪ UNKNOWN` as one segment; the gap frames are labelled `UNKNOWN`, not `HOLD`, which is why strict IoU stays at ≈ 0.75.)

**Hard negatives (fraction of clips with any `EXTENDED_HOLD`).**

| Detector | pocket 0° / 45° / 90° | phone 0° / 45° / 90° | cart push 45° / 90° |
|---|---|---|---|
| **Proposed** | 0 / 0 / 0 | 0 / 0 / 0 | **1.00 / 1.00** (bilateral flag: 1.00) |
| Gemini | 0 / 0.50 / 1.00 | 0 / 0.05 / 0.05 | 1.00 / 1.00 |
| v3-like mask | 0 / 0.80 / 1.00 | 0 / 0.55 / 1.00 | 1.00 / 1.00 |

The cart posture is genuinely an extended arm in 2D: no pose-only detector can reject it. The bilateral flag separates it from unilateral reaches (0.00 flagged) and Layer B should use it.

**Noise / tracker-glitch stress (walk FP/min ; reach recall ; spurious per clip).**

| Case | Proposed | Proposed without plausibility gate | Gemini |
|---|---|---|---|
| σ 2–5 % L | 0.00 ; 0.94 ; 0.01 | 0.00 ; 0.94 ; 0.01 | 27.9 ; 0.60 ; 0.90 |
| σ 5–8 % L | 0.00 ; 0.94 ; 0.01 | 0.00 ; 0.94 ; 0.01 | 29.4 ; 0.62 ; 1.08 |
| σ 8–12 % L | 0.00 ; 0.88 ; 0.02 | 0.00 ; 0.88 ; 0.02 | 31.3 ; 0.61 ; 1.54 |
| glitches 0.1 /s/keypoint | 0.00 ; 0.95 ; 0.01 | 0.25 ; 0.96 ; 0.06 | 31.6 ; 0.59 ; 1.37 |
| glitches 0.25 /s/keypoint (+ σ 5–8 %) | 0.00 ; 0.90 ; 0.03 | 0.31 ; 0.92 ; 0.12 | 33.8 ; 0.61 ; 1.94 |

**Ablations of the proposed detector** (walk FP nominal / vigorous, recall, IoU, extras):

| Variant | walk FP | recall | IoU | What it shows |
|---|---|---:|---:|---|
| full | 0.00 / 0.08 | 0.94 | 0.62 | — |
| no walking context | 0.00 / **9.83** | 0.94 | 0.63 | the soft gait uplift is what holds vigorous swing at bay in profile |
| elbow required | 0.00 / 0.08 | 0.94 | 0.62 | modest: 2 extra `UNKNOWN` frames per 5-frame elbow dropout, IoU 0.71 vs 0.75 |
| shoulder-width scale | 0.00 / 0.50 | **0.65** | **0.41** | the unit collapses in oblique views |
| gap ⇒ reset (Gemini-style) | 0.00 / 0.08 | 0.93 | 0.56 | 4-frame wrist dropout fragments 100 % of holds |
| no unfold gate | 0.00 / 0.08 | 1.00 | 0.69 | phone-to-ear false holds 100 % |
| dwell 0.1 s | 0.00 / **5.54** | 1.00 | 0.78 | dwell is essential against swing; pocket FP 0.12 |

Honest reading: the elbow-optional design is worth little *when gaps are short* (the bridge covers them); its value is for elbow dropouts longer than the bridge and for any tracker whose elbow is the weakest joint. The big wins come from the torso-frame excursion (view-independent rest level), the gait-scaled threshold, the unfold gate, and gap semantics.

**Reproduce:** `python run_all.py` (≈ 8 min on 2 cores) and `python run2.py` (≈ 6 min); outputs are stored in `run_all_output.txt` / `run2_output.txt` of the bench archive.

---

## 6. Evaluation on real Kanvis data

### 6.1 Annotation protocol

Per clip and arm, in **the same frame indexing as the `.npy` rows**, plus the effective FPS:

* `extend_onset` — the arm starts leaving the rest posture.
* `hold_start` — the arm is clearly extended (a human would say "extended").
* `hold_end` — the arm starts coming back.
* `retract_end` — the arm is back near the body / rest.
* `visibility` ∈ {clear, partial, depth/occluded}; `context` ∈ {walk, stand, shelf, basket, cart, phone, pocket, gesture, other} (activity labels, not intent).

Annotators correct the FSM's proposals (audit-by-exception) to save time, but the **test split must be labelled blind** to avoid anchoring on the detector. Start with 8–12 clips including clip 5 (after resolving F6) and `chunk_004`.

### 6.2 Metrics

1. **Event-level matching** (a predicted hold matches a human hold if they overlap ≥ 1 frame): recall, precision.
2. **Temporal IoU** of `EXTENDED_HOLD` vs `[hold_start, hold_end]`, online *and* refined. Target ≥ 0.65 (refined).
3. **Latency**: `t_confirm − hold_start` (target ≤ 0.65 s) and the onset error of the back-dated start (target < 0.15 s).
4. **Walking FP rate** per person-minute, by context (walk / stand / interaction), with a Poisson 95 % interval.
5. **Retraction completion**: found within 2.5 s of `hold_end`; never marked when the arm is occluded.
6. **Gap robustness**: inject synthetic 1–5-frame dropouts into *real* clips and measure the fraction of holds that survive unfragmented.

### 6.3 Splits

By session, camera or person — never by frame. Calibrate on some sessions, validate on others, test on held-out cameras/sessions; report per camera.

### 6.4 Statistics

With few events, use intervals. Zero false activations in *N* person-minutes only bounds the rate below `3/N` per minute at 95 %: to certify < 0.5 FP/min you need **≥ 6 minutes of labelled walking with zero FPs** (≥ 12 minutes to certify < 0.25/min). Bootstrap over clips/sessions for IoU and recall.

### 6.5 Ablation order and acceptance criteria

Ablation order (each step must pay for itself): v3 mask → + torso-frame excursion → + unfold gate → + FSM/hysteresis/dwell → + gap policy → + walking context → + plausibility gate.
Proposed go/no-go for replacing the viewer's episode logic: refined IoU ≥ 0.65; recall ≥ 0.85 on `clear` reaches; median latency ≤ 0.6 s; walking FP < 0.5/min (with the §6.4 sample size); ≥ 95 % of holds survive injected 1–2-frame dropouts; no case where `RETRACTED` is emitted from missing data.
Collect a **hard-negative corpus** (carts, phones, pockets, hair/face, gestures, crouching, hanging bags) — these decide the real FP rate more than walking does.

---

## 7. Limitations and failure modes

* **Depth:** reaches toward/away from the camera are weakly observable; the bench recall is 0.35–0.78 there. Mitigation: `UNKNOWN`/low confidence, camera/session calibration, multi-view or a 3D lifter in the future.
* **Low shelves:** excursion ≈ 0.6–0.9 L competes with vigorous swing; solved only with a context-conditioned lower threshold (§4.2) calibrated on real data.
* **Semantic confounders** (cart, gestures, waving): geometry cannot separate them from reaching; use bilateral flag, shelf ROI / camera calibration, Layer B.
* **Walking toward the camera:** `gait ≈ 0`; relies on amplitude and dwell.
* **Strolling shoppers** (stride ≥ 1.5 s) and **very long holds with continuous manipulation** may need a larger `tau_ext` / lower `exit_frac`.
* **Real tracker errors** (left/right swaps, long wrist snaps within reach, occlusion by shelves) are only partly modelled; the plausibility gate handles snaps that exceed limb length, not those that stay inside it.
* **Ceiling/high-angle cameras** foreshorten the torso; `L` and `a` should be calibrated per camera.
* **Interpretation constraint:** arm extension/retraction are neutral movement observations. They do not establish theft or intent. Any downstream alerting must be validated for bias and false positives and must keep human review.

---

## 8. Implementation plan (for Cursor)

| Prio | Task | Files | Acceptance |
|---|---|---|---|
| **P0** | Audit the effective FPS and the clip-5 labels (F6). Make `fps` mandatory, read from metadata, assert uniform sampling. | `har/pocket_filter/io.py`, loader | clip 5: documented FPS and a corrected label table |
| **P0** | Add `arm_state_machine.py` (Appendix A, unchanged API) + `har/tests/test_arm_state_machine.py` (the 10 tests of the bench archive). Wire `ReachConfig` to a `reach_detector` block in `pocket_filter_config.json`. | `har/pocket_filter/` | 10 tests green |
| **P0** | Viewer: panel HAR2 reads `state_online` (live) with a toggle for `state_refined`; draw `UNKNOWN` hatched. Keep `compute_arm_extend_tuck_phases` behind a flag for side-by-side comparison. | `har/pose_smooth_compare_tk.py` | frame 159 of clip 5 shows the live state |
| **P0** | CLI export of `E, D, g_u, p_v, p_h, Θ, L, gait` + plot over label bands. | CLI in module | CSV for clip 5 and `chunk_004` |
| **P1** | Label 8–12 clips (§6.1); evaluation script (§6.2); calibration per §4.1; repeat the sweep of §4.2 on real data. | `har/eval/` | §6.5 table filled |
| **P2** | Episode descriptor → Layer B feature export (`kinematics.py`): add retraction speed, min wrist–hip distance, pre-hold gait, bilateral flag. Fusion with Motion score (P1-2 of the Kanvis proposal). | `kinematics.py` | features in the audit CSV |
| **P3** | Second threshold tier for low shelves; per-camera calibration of `L`, `a`, `kappa`. | config | recall on low reaches |
| **P4** | HSMM / learned emission (§3.8) only if rule baseline plateaus; DTW templates optional. | — | beats the rule FSM on held-out cameras |

---

## 9. Open questions for the team

1. What is the **effective FPS** of `merged.npy` (12 or 24)? Is `poses_full.npy` uniformly sampled?
2. Are the x, y coordinates normalised by width/height respectively (⇒ `aspect = W/H`) or already isotropic?
3. In clip 5, is the arm raised from ≈ 122 or only from ≈ 165? (F6b.)
4. Does the deployed code implement §5's `∨ elbow ≥ 118°` literally? (F4.)
5. Camera heights/angles per site (ceiling cameras change the torso foreshortening).
6. Do low-shelf reaches matter for the theft use case? (Decides §4.2 tiering.)

---

## Appendix A — Reference implementation (`arm_reach_fsm.py`)

Pure numpy, causal, O(T), deterministic. Same file is shipped next to this document.

```python
"""
arm_reach_fsm.py -- online arm extend / retract detector (reference implementation)

Input : poses (T, 8, 2|3)  [LS, RS, LE, RE, LW, RW, LH, RH], normalised image coords,
        optional 3rd channel = confidence (<0.5 -> NaN).
Output: per-arm, per-frame state (online, causal) + events + episode descriptors.

Design (see the proposal document):
  * primary evidence uses ONLY shoulder + wrist in a torso-attached frame, so a
    missing elbow does not break the run (the "frame 166" problem);
  * scale = causal running MEDIAN of torso length (not shoulder width);
  * evidence E(t) = excursion of the wrist from the "hanging" anchor, in torso lengths,
    multiplied by a soft "arm is unfolded" gate built from the elbow (optional);
  * Schmitt-trigger FSM, dwell in SECONDS, short gaps bridged, long gaps -> UNKNOWN
    (retraction is never inferred from missing data), resume within tau_gap_resume;
  * walking context = soft multiplier on the entry threshold, never a hard veto.
Pure numpy, O(T), deterministic.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import numpy as np


class State(IntEnum):
    UNKNOWN = -1
    REST = 0
    EXTENDING = 1
    EXTENDED_HOLD = 2
    RETRACTING = 3
    RETRACTED = 4


LS, RS, LE, RE, LW, RW, LH, RH = range(8)
# (shoulder, elbow, wrist, ipsilateral hip)
ARM_IDX = {"left": (LS, LE, LW, LH), "right": (RS, RE, RW, RH)}


@dataclass
class ReachConfig:
    fps: float = 24.0
    aspect: float = 16.0 / 9.0
    conf_min: float = 0.5
    # ---- time constants [s] (converted to frames with ceil(tau * fps))
    tau_ext: float = 0.40          # dwell above th_enter that confirms EXTENDED_HOLD
    tau_exit: float = 0.12         # dwell below exit threshold that starts RETRACTING
    tau_ret: float = 0.30          # dwell below th_exit that confirms RETRACTED
    tau_rest: float = 0.25         # RETRACTED -> REST
    tau_ret_max: float = 1.50      # max time spent in RETRACTING before a forced decision
    tau_gap_bridge: float = 0.12   # gaps up to this are bridged (LOCF), min 2 frames
    tau_gap_resume: float = 1.00   # UNKNOWN may resume the previous state within this
    tau_scale: float = 3.00        # window of the running-median torso scale
    tau_level: float = 0.50        # time constant of the hold-level estimator
    # ---- thresholds, in torso lengths
    th_enter: float = 0.75         # theta_hi
    th_exit: float = 0.45          # theta_lo
    exit_frac: float = 0.60        # hold exits below max(th_exit, exit_frac * hold_level)
    reext_frac: float = 0.85       # RETRACTING -> HOLD when back above this * hold_level
    hi_frac: float = 0.70          # fraction of the dwell window that must be >= th_enter
    anchor_v: float = 1.10         # wrist-shoulder distance of a hanging arm / torso length
    rho_lo: float = 0.55           # unfold gate: |W-S| / (|S-E|+|E-W|)
    rho_hi: float = 0.80
    kappa: float = 1.2             # torso length ~= kappa * shoulder width (frontal fallback)
    # ---- gait context (soft)
    gait_v_lo: float = 0.4         # hip-centre speed [torso lengths / s]
    gait_v_hi: float = 1.2
    gait_gain: float = 0.35        # th_enter is multiplied by 1 + gain * gait
    gait_ema: float = 0.3
    # ---- plausibility gate (turns tracker glitches into gaps)
    plausibility: bool = True
    max_reach: float = 1.60        # |W-S| / L beyond this is anatomically impossible
    upper_floor: float = 0.95      # |S-E| / L upper bound floor
    fore_floor: float = 0.80       # |W-E| / L upper bound floor
    len_margin: float = 1.35       # times the running 90th percentile of the segment length
    # ---- bilateral annotation
    tau_bilateral: float = 0.50
    # ---- ablation switches (defaults = proposed design)
    use_gait: bool = True
    require_elbow: bool = False
    scale_mode: str = "torso_median"     # or "shoulder_width"
    gap_policy: str = "bridge_resume"    # or "reset"

    def n(self, tau: float, minimum: int = 1) -> int:
        return max(minimum, int(math.ceil(tau * self.fps - 1e-9)))


# --------------------------------------------------------------------------- torso
@dataclass
class TorsoInfo:
    L: Optional[float]
    v: np.ndarray          # unit vector, shoulders -> hips ("down" along the spine)
    h: np.ndarray          # unit vector orthogonal to v
    gait: float            # 0..1 walking evidence from hip-centre speed
    hip_speed: float


class TorsoTracker:
    def __init__(self, cfg: ReachConfig):
        self.cfg = cfg
        self.Lbuf = deque(maxlen=max(3, cfg.n(cfg.tau_scale)))
        self.v_last = np.array([0.0, 1.0])
        self.kc = cfg.n(0.25)
        self.cbuf: deque = deque(maxlen=self.kc + 1)
        self.gait = 0.0
        self.speed = 0.0
        self.L_last: Optional[float] = None

    @staticmethod
    def _ok(*pts) -> bool:
        return all(np.isfinite(p).all() for p in pts)

    def update(self, P: np.ndarray) -> TorsoInfo:
        cfg = self.cfg
        sl, sr, hl, hr = P[LS], P[RS], P[LH], P[RH]
        sh_ok, hp_ok = self._ok(sl, sr), self._ok(hl, hr)
        w_sh = float(np.linalg.norm(sr - sl)) if sh_ok else float("nan")
        v_vec = None
        if sh_ok and hp_ok:
            v_vec = 0.5 * (hl + hr) - 0.5 * (sl + sr)
        else:  # ipsilateral fallback(s)
            vs = [h - s for s, h in ((sl, hl), (sr, hr)) if self._ok(s, h)]
            if vs:
                v_vec = np.mean(vs, axis=0)
        L_raw = float(np.linalg.norm(v_vec)) if v_vec is not None else float("nan")
        if np.isfinite(L_raw) and L_raw > 1e-4:
            self.Lbuf.append(L_raw)
            self.v_last = v_vec / L_raw

        if cfg.scale_mode == "shoulder_width":
            L = cfg.kappa * w_sh if np.isfinite(w_sh) and w_sh > 1e-4 else self.L_last
        elif len(self.Lbuf):
            L = float(np.median(self.Lbuf))
        elif np.isfinite(w_sh) and w_sh > 1e-4:
            L = cfg.kappa * w_sh
        else:
            L = self.L_last
        if L is not None:
            self.L_last = L

        # hip-centre (fallback shoulder-centre) speed -> walking evidence
        c = None
        if hp_ok:
            c = 0.5 * (hl + hr)
        elif sh_ok:
            c = 0.5 * (sl + sr)
        self.cbuf.append(c)
        if L and c is not None and len(self.cbuf) == self.cbuf.maxlen and self.cbuf[0] is not None:
            self.speed = float(np.linalg.norm(c - self.cbuf[0])) / (self.kc / cfg.fps) / L
        g_t = float(np.clip((self.speed - cfg.gait_v_lo) / (cfg.gait_v_hi - cfg.gait_v_lo), 0, 1))
        self.gait += cfg.gait_ema * (g_t - self.gait)
        v = self.v_last
        return TorsoInfo(L, v, np.array([-v[1], v[0]]), self.gait, self.speed)


# --------------------------------------------------------------------------- arm FSM
class ArmFSM:
    def __init__(self, arm: str, cfg: ReachConfig):
        self.arm, self.cfg = arm, cfg
        self.iS, self.iE, self.iW, self.iH = ARM_IDX[arm]
        self.N_ext = cfg.n(cfg.tau_ext)
        self.N_exit = cfg.n(cfg.tau_exit, 2)
        self.N_ret = cfg.n(cfg.tau_ret)
        self.N_rest = cfg.n(cfg.tau_rest)
        self.N_ret_max = cfg.n(cfg.tau_ret_max)
        self.G_bridge = cfg.n(cfg.tau_gap_bridge, 2)
        self.N_resume = cfg.n(cfg.tau_gap_resume)
        self.alpha_level = 1.0 - math.exp(-1.0 / (cfg.fps * cfg.tau_level))
        self.state = State.REST
        self.prev_state = State.REST
        self.med = deque(maxlen=3)
        self.recent_hi = deque(maxlen=self.N_ext)
        self.last_Ef: Optional[float] = None
        self.last_feats: Optional[dict] = None
        self.last_gu = 1.0
        self.gap = 0
        self.n_el = self.n_low = self.n_exit = self.n_ret = self.n_reext = self.n_in_ret = self.n_rest = 0
        self.t_on = 0
        self.H = 0.0
        self.fl_hist = deque(maxlen=max(6, cfg.n(cfg.tau_scale)))
        self.ul_hist = deque(maxlen=max(6, cfg.n(cfg.tau_scale)))
        self.Ef_hist: list = []
        self.events: list = []
        self.episodes: list = []
        self._ep: Optional[dict] = None

    # ---- geometry --------------------------------------------------------
    def _features(self, S, E, W, tor: TorsoInfo) -> dict:
        cfg = self.cfg
        p = (W - S) / tor.L
        pv = float(p @ tor.v)
        ph = abs(float(p @ tor.h))
        D = math.hypot(pv - cfg.anchor_v, ph)
        if np.isfinite(E).all():
            a, b, c = np.linalg.norm(S - E), np.linalg.norm(W - E), np.linalg.norm(W - S)
            rho = c / max(a + b, 1e-9)
            self.last_gu = float(np.clip((rho - cfg.rho_lo) / (cfg.rho_hi - cfg.rho_lo), 0, 1))
        return dict(D=D, gu=self.last_gu, pv=pv, ph=ph, theta=math.degrees(math.atan2(ph, pv)),
                    r=math.hypot(pv, ph))

    def _plausible(self, S, E, W, L):
        """Drop elbow / wrist samples whose limb lengths are anatomically implausible (tracker glitches).
        Only UPPER bounds are used: genuine foreshortening can legitimately shrink a limb."""
        cfg = self.cfg
        if np.isfinite(S).all() and np.isfinite(E).all():
            u = float(np.linalg.norm(E - S)) / L
            ub = cfg.upper_floor
            if len(self.ul_hist) >= 6:
                ub = max(ub, cfg.len_margin * float(np.percentile(self.ul_hist, 90)))
            if u > ub:
                E = np.full(2, np.nan)
            else:
                self.ul_hist.append(u)
        if np.isfinite(W).all():
            bad = np.isfinite(S).all() and float(np.linalg.norm(W - S)) / L > cfg.max_reach
            if not bad and np.isfinite(E).all():
                f = float(np.linalg.norm(W - E)) / L
                ub = cfg.fore_floor
                if len(self.fl_hist) >= 6:
                    ub = max(ub, cfg.len_margin * float(np.percentile(self.fl_hist, 90)))
                if f > ub:
                    bad = True
                else:
                    self.fl_hist.append(f)
            if bad:
                W = np.full(2, np.nan)
        return E, W

    # ---- one frame -------------------------------------------------------
    def step(self, t: int, P: np.ndarray, tor: TorsoInfo, walk_prob: Optional[float] = None) -> dict:
        cfg = self.cfg
        S, E, W = P[self.iS], P[self.iE], P[self.iW]
        if cfg.plausibility and tor.L is not None:
            E, W = self._plausible(S, E, W, tor.L)
        core_ok = tor.L is not None and np.isfinite(S).all() and np.isfinite(W).all()
        if cfg.require_elbow:
            core_ok = core_ok and np.isfinite(E).all()
        imputed = False
        if core_ok:
            self.gap = 0
            f = self._features(S, E, W, tor)
            self.last_feats = f
            self.med.append(f["D"] * f["gu"])
            Ef = float(np.median(self.med))
            self.last_Ef = Ef
            if self.state == State.UNKNOWN:
                self.state = self.prev_state
                self.n_exit = 0
                self.events.append(dict(event="RESUMED", t=t))
        else:
            self.gap += 1
            if self.gap <= self.G_bridge and self.last_Ef is not None and cfg.gap_policy == "bridge_resume":
                Ef, f, imputed = self.last_Ef, self.last_feats, True
            else:
                self._on_long_gap(t)
                self.Ef_hist.append(float("nan"))
                return dict(state=self.state, Ef=float("nan"), feats=None, imputed=False, th_hi=float("nan"))

        gw = walk_prob if walk_prob is not None else (tor.gait if cfg.use_gait else 0.0)
        th_hi = cfg.th_enter * (1.0 + cfg.gait_gain * gw)
        th_lo = cfg.th_exit
        self.Ef_hist.append(Ef)
        self._transition(t, Ef, th_hi, th_lo, f)
        return dict(state=self.state, Ef=Ef, feats=f, imputed=imputed, th_hi=th_hi)

    # ---- gaps ------------------------------------------------------------
    def _on_long_gap(self, t: int):
        """Called for every invalid frame beyond the bridge length. Retraction is NEVER inferred from missing data."""
        cfg, st = self.cfg, self.state
        if st in (State.EXTENDED_HOLD, State.RETRACTING):
            if cfg.gap_policy == "bridge_resume":
                self.prev_state, self.state = st, State.UNKNOWN
                self.events.append(dict(event="STATE_UNKNOWN", t=t))
            else:                                   # ablation: legacy behaviour, reset
                self._close_episode(t, truncated=True)
                self.state = State.REST
                self.med.clear()
                self.recent_hi.clear()
        elif st == State.UNKNOWN:
            if self.gap > self.N_resume:            # too long to trust the old state
                self._close_episode(t, truncated=True)
                self.events.append(dict(event="EPISODE_TRUNCATED", t=t))
                self.state = State.REST
                self.med.clear()
                self.recent_hi.clear()
        elif st == State.EXTENDING:                 # unconfirmed -> drop
            self.state = State.REST
            self.recent_hi.clear()

    # ---- FSM -------------------------------------------------------------
    def _transition(self, t, Ef, th_hi, th_lo, f):
        cfg, s = self.cfg, self.state
        if s == State.REST or s == State.RETRACTED:
            if s == State.RETRACTED:
                self.n_rest += 1
                if Ef < th_hi and self.n_rest >= self.N_rest:
                    self.state = State.REST
            if Ef >= th_hi and self.state in (State.REST, State.RETRACTED):
                self.state = State.EXTENDING
                self.t_on, self.n_el, self.n_low = t, 1, 0
                self.recent_hi.clear()
                self.recent_hi.append(True)
        elif s == State.EXTENDING:
            self.n_el += 1
            self.recent_hi.append(Ef >= th_hi)
            self.n_low = self.n_low + 1 if Ef < th_lo else 0
            if self.n_low >= self.N_exit or self.n_el >= 3 * self.N_ext + self.N_exit:
                self.state = State.REST
            elif (self.n_el >= self.N_ext and len(self.recent_hi) == self.N_ext
                  and sum(self.recent_hi) >= cfg.hi_frac * self.N_ext and Ef >= th_lo):
                self.state = State.EXTENDED_HOLD
                lv = [x for x in self.Ef_hist[-self.N_ext:] if np.isfinite(x)]
                self.H = float(np.median(lv))
                self.n_exit = 0
                k = self.t_on                      # refine onset: walk back to the th_lo crossing
                while k > 0 and np.isfinite(self.Ef_hist[k - 1]) and self.Ef_hist[k - 1] >= th_lo:
                    k -= 1
                self._ep = dict(extend_start=k, t_cross=self.t_on, confirm=t, peak=self.H,
                                theta_peak=f["theta"], pv_peak=f["pv"], ph_peak=f["ph"])
                self.events.append(dict(event="EXTENDED_HOLD", t=t, extend_start=k, t_cross=self.t_on))
        elif s == State.EXTENDED_HOLD:
            exit_th = max(th_lo, cfg.exit_frac * self.H)
            if Ef >= exit_th:
                self.H += self.alpha_level * (Ef - self.H)
            if self._ep is not None and Ef > self._ep["peak"]:
                self._ep.update(peak=Ef, theta_peak=f["theta"], pv_peak=f["pv"], ph_peak=f["ph"])
            self.n_exit = self.n_exit + 1 if Ef < exit_th else 0
            if self.n_exit >= self.N_exit:
                self.state = State.RETRACTING
                self.n_ret = self.n_reext = self.n_in_ret = 0
                t0 = t - self.n_exit + 1
                self._ep["hold_end"] = t0
                self.events.append(dict(event="RETRACTING", t=t, t_start=t0))
        elif s == State.RETRACTING:
            self.n_in_ret += 1
            self.n_reext = self.n_reext + 1 if Ef >= max(th_hi, cfg.reext_frac * self.H) else 0
            self.n_ret = self.n_ret + 1 if Ef < th_lo else 0
            if self.n_reext >= self.N_exit:
                self.state, self.n_exit = State.EXTENDED_HOLD, 0
                self._ep.pop("hold_end", None)
                self.events.append(dict(event="REEXTENDED", t=t))
            elif self.n_ret >= self.N_ret:
                self.state, self.n_rest = State.RETRACTED, 0
                self._ep.update(retract_end=t - self.n_ret + 1, retract_confirm=t, end_pv=f["pv"], end_ph=f["ph"])
                self._close_episode(t)
                self.events.append(dict(event="RETRACTED", t=t))
            elif self.n_in_ret >= self.N_ret_max:
                if Ef >= th_hi:
                    self.state, self.n_exit, self.H = State.EXTENDED_HOLD, 0, Ef
                    self._ep.pop("hold_end", None)
                else:
                    self.state, self.n_rest = State.RETRACTED, 0
                    self._ep.update(retract_end=t, retract_confirm=t, partial=True, end_pv=f["pv"], end_ph=f["ph"])
                    self._close_episode(t)
                    self.events.append(dict(event="RETRACTED", t=t, partial=True))

    def _close_episode(self, t, truncated=False):
        if self._ep is None:
            return
        ep = self._ep
        ep.setdefault("hold_end", t)
        ep["truncated"] = truncated
        ep["arm"] = self.arm
        self.episodes.append(ep)
        self._ep = None


# --------------------------------------------------------------------------- clip API
def prepare(poses: np.ndarray, cfg: ReachConfig) -> np.ndarray:
    P = np.array(poses[..., :2], dtype=float)
    if poses.shape[-1] >= 3:
        P[poses[..., 2] < cfg.conf_min] = np.nan
    P[..., 0] *= cfg.aspect
    return P


def process_clip(poses: np.ndarray, cfg: Optional[ReachConfig] = None, walk_prob: Optional[np.ndarray] = None) -> dict:
    """Run both arms causally over a clip. Returns per-arm dict of arrays + events + episodes."""
    cfg = cfg or ReachConfig()
    P = prepare(poses, cfg)
    T = len(P)
    tracker = TorsoTracker(cfg)
    arms = {a: ArmFSM(a, cfg) for a in ("left", "right")}
    out = {a: dict(state=np.zeros(T, int), Ef=np.full(T, np.nan), D=np.full(T, np.nan), gu=np.full(T, np.nan),
                   pv=np.full(T, np.nan), ph=np.full(T, np.nan), theta=np.full(T, np.nan),
                   imputed=np.zeros(T, bool), th_hi=np.full(T, np.nan)) for a in arms}
    gait = np.zeros(T)
    Ls = np.full(T, np.nan)
    for t in range(T):
        tor = tracker.update(P[t])
        gait[t] = tor.gait
        Ls[t] = tor.L if tor.L else np.nan
        wp = None if walk_prob is None else float(walk_prob[t])
        for a, fsm in arms.items():
            r = fsm.step(t, P[t], tor, wp)
            o = out[a]
            o["state"][t] = int(r["state"])
            o["Ef"][t] = r["Ef"]
            o["imputed"][t] = r["imputed"]
            o["th_hi"][t] = r["th_hi"]
            if r["feats"]:
                for k in ("D", "gu", "pv", "ph", "theta"):
                    o[k][t] = r["feats"][k]
    for a, fsm in arms.items():
        out[a]["events"] = fsm.events
        out[a]["episodes"] = fsm.episodes
        out[a]["state_refined"] = refine_states(out[a]["state"], fsm.events, fsm.episodes, cfg)
    return dict(arms=out, gait=gait, L=Ls, cfg=cfg)


def refine_states(state_online: np.ndarray, events: list, episodes: list, cfg: ReachConfig) -> np.ndarray:
    """Retrospective (non-causal) labelling: back-date the hold to the moment the arm was
    clearly extended and the retraction to its first frame. Does not change the online output."""
    s = state_online.copy()
    for ep in episodes:
        a, c = ep["extend_start"], ep["confirm"]
        s[a:ep["t_cross"]] = State.EXTENDING
        s[ep["t_cross"]:c] = State.EXTENDED_HOLD
        he = ep.get("hold_end", None)
        re_ = ep.get("retract_end", None)
        if he is not None and re_ is not None and re_ > he:
            s[he:re_] = State.RETRACTING
    return s


def rising_edges(mask: np.ndarray) -> list:
    m = np.asarray(mask, bool)
    return [int(i) for i in np.flatnonzero(m & ~np.r_[False, m[:-1]])]


def bilateral_flag(result: dict, cfg: Optional[ReachConfig] = None) -> np.ndarray:
    """True where BOTH arms have been in EXTENDED_HOLD (or UNKNOWN-inside-hold) simultaneously for >= tau_bilateral.
    Typical of pushing a cart / carrying a large object, rarely of a unilateral shelf reach. Annotation only."""
    cfg = cfg or result["cfg"]
    both = np.ones(len(result["gait"]), bool)
    for a in ("left", "right"):
        st = result["arms"][a]["state"]
        both &= (st == State.EXTENDED_HOLD) | (st == State.UNKNOWN)
    n = cfg.n(cfg.tau_bilateral)
    out = np.zeros_like(both)
    run = 0
    for t, b in enumerate(both):
        run = run + 1 if b else 0
        if run >= n:
            out[t - run + 1:t + 1] = True
    return out


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    """python arm_reach_fsm.py poses.npy --fps 24 [--aspect 1.7778] [--csv out.csv]"""
    import argparse
    import csv

    ap = argparse.ArgumentParser(description="Online arm extend/retract detector (reference implementation)")
    ap.add_argument("npy")
    ap.add_argument("--fps", type=float, required=True, help="EFFECTIVE pose sampling rate (check meta.json!)")
    ap.add_argument("--aspect", type=float, default=16.0 / 9.0, help="image width / height (1.0 if x,y already isotropic)")
    ap.add_argument("--csv", help="write per-frame features / states")
    a = ap.parse_args(argv)
    poses = np.load(a.npy)
    res = process_clip(poses, ReachConfig(fps=a.fps, aspect=a.aspect))
    for arm in ("left", "right"):
        r = res["arms"][arm]
        print(f"[{arm}] events:", [(e["event"], e["t"]) for e in r["events"]])
        for ep in r["episodes"]:
            print(f"[{arm}] episode:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ep.items()})
    if a.csv:
        cols = ["frame", "arm", "state", "state_refined", "E", "D", "unfold_gate", "pv", "ph", "theta_deg",
                "imputed", "th_enter_used", "L", "gait"]
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for arm in ("left", "right"):
                r = res["arms"][arm]
                for t in range(len(res["gait"])):
                    w.writerow([t, arm, State(int(r["state"][t])).name, State(int(r["state_refined"][t])).name,
                                r["Ef"][t], r["D"][t], r["gu"][t], r["pv"][t], r["ph"][t], r["theta"][t],
                                int(r["imputed"][t]), r["th_hi"][t], res["L"][t], res["gait"][t]])


if __name__ == "__main__":
    main()
```

## Appendix B — Tests and bench archive

`test_arm_reach_fsm.py` (10 tests): hold emitted without waiting for retraction; **prefix invariance (causality)**; 1/2/5-frame elbow dropout does not split the hold; a long wrist gap goes `UNKNOWN` and never `RETRACTING/RETRACTED`; gap > 1 s truncates the episode; confidence channel masked; dwell in seconds (12 vs 24 Hz); nominal walking never triggers; unilateral reach is not bilateral; determinism.

Bench archive (`arm_reach_validation_bench.zip`): `synth.py` (simulator), `bench.py` (detectors + metrics), `gemini_ref.py` (Gemini's code verbatim), `run_all.py`, `run2.py`, `test_arm_reach_fsm.py`, and the stored outputs.

## References

* Drillis R., Contini R., Bluestein M. (1966). *Body Segment Parameters: A Survey of Measurement Techniques.* Artificial Limbs 10(1): 44–66 — segment-to-stature ratios as tabulated in Winter, *Biomechanics and Motor Control of Human Movement* (used only as priors for `a`, `kappa`, limb-length bounds and in the simulator).
* Master document `HAND_TO_BODY_Y_EXTEND_RETRACT_COMPLETO.md` and the Gemini, Grok and ChatGPT proposals supplied with it (analysed in §2).

*End of proposal.*
