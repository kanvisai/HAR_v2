# Pose skeleton smoothing & stabilization (HAR_v2 / Kanvis)

**Status:** experimental tooling + library pipeline (Nov 2025).  
**Audience:** engineers and downstream agents reviewing alternatives.  
**Scope:** offline preprocessing of `poses_full.npy` from YOLO26s-style estimators at ~12 fps—not yet wired into production HAR/C3.

---

## 1. Problem statement

Kanvis stores per-chunk skeletons as NumPy arrays `(T, 8, 2)` or `(T, 8, 3)` (xy + optional confidence). When pose quality is moderate (e.g. YOLO26s @ 12 fps):

- **High-frequency jitter** on wrists/elbows inflates kinematic velocity in HAR (`wrist_approach_speed`, pocket deltas) and looks unnatural in review.
- **Global translation noise** (whole skeleton shifts) mimics body motion.
- Naive temporal smoothing can (**a**) blur real fast gestures (theft), (**b**) “ghost” poses into empty tail frames, (**c**) feel like **slow motion** if EMA/hold is applied to all joints.

We implemented a **review tool** and a **composable filter pipeline** to compare raw vs filtered sequences before exporting smoothed `.npy` files.

---

## 2. Delivered artifacts

| Artifact | Role |
|----------|------|
| `har/pose_smooth_compare_tk.py` | Tkinter side-by-side viewer (raw left, filtered right); median window; optional stabilization; save smoothed npy; playback fps default 12; play range limited to frames with valid person. |
| `har/har_actions/pose.py` | `smooth()`, `smooth_poses_pipeline()`, hip drift correction, core-only EMA, quiet torso hold, validity masking, `content_frame_range()`. |
| `har/pocket_filter/io.py` | Existing loader (conf channel → NaN under threshold). Unchanged; filtering is **pre-HAR**. |

**CLI export (no GUI):**

```bash
cd har
.venv/bin/python3 pose_smooth_compare_tk.py /path/poses_full.npy --save --window 5
.venv/bin/python3 pose_smooth_compare_tk.py /path/poses_full.npy --save --stabilize --window 5
```

Output naming: `poses_full_smoothed_w5.npy` or `poses_full_smoothed_w5_stab.npy` (same shape as input; conf channel preserved when present).

**Recommended starting point @ 12 fps:** median window **5**, stabilization **on** for corridor/static FP review; window **3** and stabilization **off** when auditing fast pocket motion.

---

## 3. Skeleton layout

8 COCO-style upper-body points (normalized image coordinates, y down):

| Index | Joint |
|-------|--------|
| 0–1 | shoulders L/R |
| 2–3 | elbows L/R |
| 4–5 | wrists L/R |
| 6–7 | hips L/R |

**Core set** (torso): indices `{0, 1, 6, 7}` = `_CORE_JOINTS`.

---

## 4. Pipeline overview

```mermaid
flowchart LR
  R[Raw poses xy] --> M{Median window w >= 3?}
  M -->|yes| MED[Per-joint temporal median]
  M -->|no| COPY[Copy]
  MED --> STAB{Stabilize on?}
  COPY --> STAB
  STAB -->|no| MASK
  STAB -->|yes| HIP[Hip drift correction]
  HIP --> EMA[EMA on core joints only]
  EMA --> QUIET[Quiet torso hold with hysteresis]
  QUIET --> MASK[Mask invalid frames from raw]
  MASK --> OUT[Smoothed output]
```

Entry point: `smooth_poses_pipeline(poses, window=5, stabilize=False)`.

---

## 5. Mathematical description

### 5.1 Notation

- Sequence \(\mathbf{P}_t \in \mathbb{R}^{8 \times 2}\), \(t = 0..T-1\).
- Joint \(k\), observation \(\mathbf{p}_{t,k} \in \mathbb{R}^2\) (may be NaN).
- \(\|\cdot\|\) = Euclidean norm in normalized coordinates.

### 5.2 Stage A — Temporal median (optional)

For odd window \(w = 2h+1\):

\[
\tilde{\mathbf{p}}_{t,k} = \mathrm{median}\big\{ \mathbf{p}_{t+h',k} : h' \in [-h,h],\ \mathbf{p}_{t+h',k}\ \text{finite} \big\}
\]

Implemented as `nanmedian` along a sliding axis (`smooth()`). **NaN padding** at clip edges; missing joints are not imputed from thin air within a single joint stream—if all values in the window are NaN, result stays NaN.

**Time span @ 12 fps:** \(w=5 \Rightarrow\) ~0.42 s locality; \(w=3 \Rightarrow\) ~0.25 s.

### 5.3 Stage B — Hip-centered drift correction (`correct_hip_drift`)

Hip center per frame (when at least one hip is valid):

\[
\mathbf{c}_t = \frac{1}{|\mathcal{H}_t|} \sum_{k \in \mathcal{H}_t} \mathbf{p}_{t,k}, \quad \mathcal{H}_t \subseteq \{\text{left hip}, \text{right hip}\}
\]

Exponential smoothing of the **trajectory** (not each joint):

\[
\mathbf{s}_t = \begin{cases}
\mathbf{c}_t & t = t_0 \\
\alpha \mathbf{c}_t + (1-\alpha)\mathbf{s}_{t-1} & \text{else}
\end{cases}
\quad (\alpha = 0.35\ \text{in current production preset})
\]

Rigid shift applied to **all valid joints** in frame \(t\):

\[
\mathbf{p}'_{t,k} = \mathbf{p}_{t,k} + (\mathbf{s}_t - \mathbf{c}_t)
\]

**Intent:** remove uncorrelated global translation jitter while leaving relative pose mostly intact.  
**Limitation:** true walking still moves \(\mathbf{c}_t\); low \(\alpha\) lags during acceleration (perceived “drag” if applied to limbs—see §5.5).

### 5.4 Stage C — Core-only EMA (`ema_temporal_joints`)

For \(k \in \text{Core}\) only:

\[
\hat{\mathbf{p}}_{t,k} = \begin{cases}
\mathbf{p}'_{t,k} & \text{first valid} \\
\beta \mathbf{p}'_{t,k} + (1-\beta)\hat{\mathbf{p}}_{t-1,k} & \text{else}
\end{cases}
\quad (\beta = 0.58)
\]

Elbows/wrists **unchanged** in this stage (passed through from post-hip output).

Frames with `< 4` valid joints skipped (no state update; no ghost fill).

### 5.5 Stage D — Quiet torso stabilization (`stabilize_when_quiet`)

**Motion metric** on core joints between consecutive valid frames:

\[
\delta_t = \max_{k \in \text{Core}} \left\| \mathbf{p}'_{t,k} - \mathbf{p}'_{t-1,k} \right\|
\]

**Hysteresis FSM:**

- Enter quiet if \(\delta_t \le \tau_{\mathrm{on}}\) (\(\tau_{\mathrm{on}} = 0.005\)).
- Exit quiet if \(\delta_t \ge \tau_{\mathrm{off}}\) (\(\tau_{\mathrm{off}} = 0.020\)).

While **quiet**, only core joints are low-pass held:

\[
\mathbf{h}_{t,k} \leftarrow (1-\gamma)\mathbf{h}_{t-1,k} + \gamma \mathbf{p}'_{t,k}, \quad k \in \text{Core},\ \gamma = 0.22
\]

Output: \(\mathbf{p}''_{t} = \mathbf{p}'_{t}\) but \(\mathbf{p}''_{t,k} = \mathbf{h}_{t,k}\) for \(k \in \text{Core}\). **Arms always keep** \(\mathbf{p}'_{t,k}\) (fixes earlier “slow motion” on gesturing limbs).

While **not quiet**, \(\mathbf{h}_t \leftarrow \mathbf{p}'_t\) (full reset).

### 5.6 Stage E — Validity mask (anti-ghost)

Let \(n^{\mathrm{raw}}_t\) = count of finite joints in **original** raw frame. If \(n^{\mathrm{raw}}_t < 4\):

\[
\mathbf{p}''_{t,k} \leftarrow \mathrm{NaN}\ \forall k
\]

Prevents filtered state (EMA/quiet) from painting skeletons into padding where YOLO found no person.

---

## 6. GUI behaviour (review tool)

- Side-by-side render; wrists highlighted (pocket-sensitivity).
- **Playback** uses user **display fps** (default 12), independent of clip `meta.json` fps (shown as reference).
- **Play range:** `content_frame_range()` → first/last frame with \(\ge 4\) valid joints; player stops at last content frame (no endless tail).
- Save preserves `(T,8,3)` by copying channel 3 from source.

---

## 7. Operational tuning (@ 12 fps, YOLO26s)

| Knob | Effect |
|------|--------|
| Median `w` | Noise vs gesture bandwidth; primary lever for wrists. |
| Stabilize on | Torso quieting + hip shift; arms remain responsive (v2 behaviour). |
| \(\alpha\) hip | Higher → less global lag, more residual jitter. |
| \(\tau_{\mathrm{on}}, \tau_{\mathrm{off}}\) | How easily “standing still” mode engages during slow drift. |
| \(\gamma\) quiet blend | Lower → more frozen torso, higher risk of sluggish appearance. |

**Empirical note:** Full-body EMA + quiet on all joints (reverted) caused obvious **slow-motion** artefact; current design **decouples torso vs limbs**.

---

## 8. Known limitations

1. **No bone-length constraints** — distances shoulder–elbow can still breathe.
2. **No rotation / root angle model** — hip shift is translation-only.
3. **Normalized coords** — thresholds (\(\tau\), \(\delta\)) are not metric in centimetres; depend on bbox scale.
4. **Median can spread signal** into short invalid gaps if neighbours are valid (mitigated by final mask, not by gap logic).
5. **Not integrated** in `evaluate_pocket_with_policy` / C3 yet—offline or future ingest flag only.
6. **Fast theft** near noise floor: any low-pass may attenuate true snap; requires labelled FP/FN sweep.

---

## 9. Open questions for other agents

Please propose **concrete alternatives** (pseudo-code or references welcome) for:

### 9.1 Filtering / estimation

1. **One Euro Filter** (Casiez et al.) per joint with speed-dependent cutoff — often best for interactive 3D; parameters at 12 fps?
2. **Savitzky–Golay** on each coordinate — preserves derivatives better than median for some gesture classes?
3. **Kalman / RTS smoother** with constant-velocity or constant-acceleration model per joint (or 2D position+velocity state).
4. **Butterworth / Gaussian** low-pass with cutoff expressed in Hz and tuned to Nyquist at 12 fps (~6 Hz).
5. **Robust regression** (Huber) over temporal window instead of median.

### 9.2 Structure-aware smoothing

6. **Bone-length projection** after filter: enforce \( \| \mathbf{p}_{\mathrm{elbow}} - \mathbf{p}_{\mathrm{shoulder}} \| \approx \ell_k \) with soft penalty or hard projection each frame.
7. **Kinematic tree filter** (smooth root translation + joint angles instead of xy).
8. **SE(2) or similarity transform** fit of skeleton to previous frame (align then smooth residuals).

### 9.3 Gating / adaptivity

9. **Confidence-weighted** fusion using YOLO conf channel (already available in `(T,8,3)`): smooth less when \(\mathrm{conf}\) high?
10. **Per-limb adaptive windows** — short for wrists, long for hips.
11. **Replace hysteresis quiet-mode** with explicit **stationary detector** on hip speed distribution (compare to HAR `hip_speed_norm`).

### 9.4 Learning-based

12. Lightweight **temporal CNN / GCN** denoiser trained on paired noisy/clean poses (if clean data exists).
13. **Test-time optimal tracking** reusing box/person track IDs across frames (if available in Kanvis export).

### 9.5 Product integration

14. Where should filtering live: **Kanvis pose export**, **MinIO ETL**, or **inside HAR** (`pose_smooth_window` config)?
15. Should smoothed npy **replace** or **sidecar** (`poses_full_filtered.npy`) for audit trail?
16. Acceptance metrics: wrist velocity variance, bone-length std, pocket FP rate on `falsos positivos` set, FN on labelled theft.

---

## 10. Suggested evaluation protocol (for comparators)

1. Fixed clip list from `data_result` / Kanvis FP folder (~30 clips: static, walk, arm-swing, clear pocket).
2. Metrics per clip:
   - \(\mathrm{std}(\|\mathbf{p}_{t,k}-\mathbf{p}_{t-1,k}\|)\) for wrists vs hips.
   - Bone length range per limb.
   - HAR outputs: `movement.wrist_approach_speed`, `hand_to_body_raw`, `hand_to_body_confidence` (before/after).
3. Human blind review: “natural / sluggish / over-jitter” Likert score.
4. Report Pareto: best visual at minimal HAR score drift on labelled positives.

---

## 11. Reference code map

| Function | File |
|----------|------|
| `smooth()` | `har/har_actions/pose.py` |
| `smooth_poses_pipeline()` | `har/har_actions/pose.py` |
| `correct_hip_drift()` | `har/har_actions/pose.py` |
| `ema_temporal_joints()` | `har/har_actions/pose.py` |
| `stabilize_when_quiet()` | `har/har_actions/pose.py` |
| `mask_sequence_to_raw_validity()` | `har/har_actions/pose.py` |
| Viewer + export | `har/pose_smooth_compare_tk.py` |

---

## 12. Version history (changelog snippet)

| Date | Change |
|------|--------|
| 2025-11-28 | Initial median + full-body stabilize (EMA + quiet); ghost frames on tail. |
| 2025-11-28 | Validity mask + playback content range; save npy. |
| 2025-11-28 | Torso-only quiet + core-only EMA; faster hip \(\alpha\); UI playback fps. |
| 2025-11-28 | This document for external agent review. |

---

**Request to reviewing agents:** respond with 1–3 favoured alternatives from §9, suggested default parameters @ 12 fps, and whether they should be **visually biased** (review UX) or **metric biased** (HAR pocket recall/precision). Include links/papers where possible.