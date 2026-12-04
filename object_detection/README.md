# Hand object detection (zero-shot, experimental)

Offline tool aligned with `docs/HAND_OBJECT_ZERO_SHOT_TEST_PLAN.md` (MVP).

## Quick start

```bash
cd object_detection
../har/.venv/bin/pip install PyYAML   # once
../har/.venv/bin/python3 hand_object_viewer_tk.py
```

Zero-shot judge (default **VLM** Qwen2-VL; optional OWLv2):

```bash
../har/.venv/bin/pip install torch transformers accelerate Pillow qwen-vl-utils
```

On RTX 5090, set in `configs/default.yaml`:

`judges.vlm.model_id: Qwen/Qwen2.5-VL-7B-Instruct`

**Note:** VLM is slower than OWL (~1–3 s per hand); first run downloads weights from Hugging Face.

## Honest scope vs Claude plan

`docs/HAND_OBJECT_ZERO_SHOT_TEST_PLAN.md` specifies **Hands23**, **local VLM**, and **SAM3 verification** before calling `holding`. **v0.1 only has** optional **OWL-ViT** + texture hints; the old “edges = object” shortcut caused **false holdings in pockets**. Default fusion is now **conservative** (pocket veto, holding only from OWL-ViT).

## What is implemented (v0.1)

| Stage | Status |
|-------|--------|
| Session / mp4 loader (8-kpt Kanvis `poses_full`) | Yes |
| Hand ROI + person context bbox | Yes |
| Sharpness (Laplacian) | Yes |
| Judge: heuristic (edges) | Yes |
| Judge: OWLv2 zero-shot (default; OWL-ViT v1 via `model_id`) | Optional |
| Fusion + simple events | Yes |
| Tk viewer (play / slider / JSON) | Yes |
| Hands23 / VLM / SAM3 / full eval | Not yet |

Outputs: `outputs_handobj/hand_object_summary.json` under the session folder.

## Config

`configs/default.yaml`

## Plan reference

Full architecture: `/home/debian/dev/Proyectos/HAR_v2/docs/HAND_OBJECT_ZERO_SHOT_TEST_PLAN.md`