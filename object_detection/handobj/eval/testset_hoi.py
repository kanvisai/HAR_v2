"""Shared helpers for HOI-DETR labeled testset evaluation."""
from __future__ import annotations

import json
import math
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# Categories HOI + reglas L/R pueden evaluar (sin carrito/contenedor).
HOI_EVAL_CATEGORY_IDS = frozenset({1, 2, 3, 10, 11, 12})

# Cobertura sobre frames evaluables (sin unknown en mano objetivo).
DEFAULT_EVAL_MIN_COVERAGE = 0.50
DEFAULT_EVAL_MIN_COVERAGE_STRICT = 0.70
DEFAULT_PASS_METRIC = "evaluable"
DEFAULT_MIN_EVALUABLE_FRAMES = 3
# Acción: fracción de segundos (dentro de la ventana) con ≥1 frame evaluable acertado.
DEFAULT_MIN_PRESENCE_SEC_RATE = 0.50
DEFAULT_MIN_PRESENCE_SECONDS = 1
DEFAULT_MIN_TRACE_OVERLAP = 0.45

CATEGORY_EXPECT_HOLDING = frozenset({1, 2, 3})
CATEGORY_EXPECT_EMPTY = frozenset({10, 11, 12})


def parse_time_label(value: str) -> float:
    """MM:SS or HH:MM:SS → seconds (float)."""
    s = str(value).strip()
    parts = s.split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    raise ValueError(f"Invalid time label: {value!r}")


def load_testset(path: Path) -> dict[str, Any]:
    data = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Testset root must be a JSON object")
    if "clips" not in data or not isinstance(data["clips"], list):
        raise ValueError("Testset must contain a 'clips' array")
    return data


def category_map_from_testset(data: dict) -> dict[int, dict]:
    cats = data.get("categories")
    if isinstance(cats, list):
        return {int(c["id"]): c for c in cats if "id" in c}
    return {}


def max_yolo_persons_in_frames(frames) -> int | None:
    """Máximo de personas YOLO en frames; None si no hay metadatos YOLO."""
    vals = [
        int(fr.yolo_person_count)
        for fr in frames
        if getattr(fr, "yolo_person_count", None) is not None
    ]
    if not vals:
        return None
    return max(vals)


def interval_has_multi_person(
    frames,
    *,
    max_persons: int = 1,
) -> tuple[bool, int | None]:
    """
    True si en el intervalo YOLO ve más de max_persons en algún frame muestreado.
    Sin datos YOLO → False (no filtrar clips Kanvis con npy legacy).
    """
    peak = max_yolo_persons_in_frames(frames)
    if peak is None:
        return False, None
    return peak > int(max_persons), peak


def clip_multi_person_in_any_action(
    timeline_frames: list,
    actions: list[dict],
    *,
    frame_ts_s: Callable[[object], float],
    max_persons: int = 1,
    only_eval_categories: bool = True,
) -> tuple[bool, int | None, int | None]:
    """Si algún intervalo evaluable tiene >max_persons → ignorar todo el clip."""
    for ai, act in enumerate(actions):
        cat = int(act.get("categories", act.get("category", -1)))
        if only_eval_categories and cat not in HOI_EVAL_CATEGORY_IDS:
            continue
        try:
            t0 = parse_time_label(act["start"])
            t1 = parse_time_label(act["end"])
        except (KeyError, ValueError):
            continue
        subset = [
            fr
            for fr in timeline_frames
            if t0 - 1e-6 <= frame_ts_s(fr) <= t1 + 1e-6
        ]
        bad, peak = interval_has_multi_person(subset, max_persons=max_persons)
        if bad:
            return True, peak, ai
    return False, None, None


def target_hands_for_category(category_id: int) -> tuple[str, ...]:
    if category_id in (1, 10):
        return ("left",)
    if category_id in (2, 11):
        return ("right",)
    if category_id in (3, 12):
        return ("left", "right")
    return ("left", "right")


def frame_evaluable_for_category(
    left_label: str | None,
    right_label: str | None,
    category_id: int,
) -> bool:
    """Frame cuenta en cobertura 'evaluable' si la mano objetivo no es unknown."""
    ll = left_label or "unknown"
    rr = right_label or "unknown"
    hands = target_hands_for_category(category_id)
    for side in hands:
        lab = ll if side == "left" else rr
        if lab not in ("holding", "empty"):
            return False
    return True


def action_presence_stats(
    frame_labels: list[tuple[str, str]],
    timestamps_s: list[float],
    *,
    category_id: int,
    start_s: float,
    end_s: float,
) -> dict[str, float | int]:
    """
  Por cada segundo de la ventana [start_s, end_s), ¿hay al menos un frame
  evaluable que cumple la etiqueta (objeto en mano / mano vacía)?
  """
    if len(frame_labels) != len(timestamps_s):
        raise ValueError("frame_labels and timestamps_s length mismatch")
    duration = max(0.0, float(end_s) - float(start_s))
    n_sec = max(1, int(math.ceil(duration - 1e-9)))
    sec_hit = [False] * n_sec
    sec_evaluable = [0] * n_sec
    for (ll, rr), ts in zip(frame_labels, timestamps_s):
        bi = int(math.floor(float(ts) - float(start_s)))
        if bi < 0 or bi >= n_sec:
            continue
        if not frame_evaluable_for_category(ll, rr, category_id):
            continue
        sec_evaluable[bi] += 1
        if frame_matches_category(ll, rr, category_id):
            sec_hit[bi] = True
    n_hit = sum(1 for x in sec_hit if x)
    return {
        "n_action_seconds": n_sec,
        "n_seconds_with_match": n_hit,
        "presence_sec_rate": n_hit / n_sec,
        "n_seconds_with_evaluable": sum(1 for c in sec_evaluable if c > 0),
    }


def resolve_action_pass(
    *,
    coverage_all: float,
    coverage_evaluable: float,
    n_evaluable_frames: int,
    min_coverage: float,
    pass_metric: str = DEFAULT_PASS_METRIC,
    min_evaluable_frames: int = DEFAULT_MIN_EVALUABLE_FRAMES,
    presence_sec_rate: float = 0.0,
    n_seconds_with_match: int = 0,
    min_presence_sec_rate: float = DEFAULT_MIN_PRESENCE_SEC_RATE,
    min_presence_seconds: int = DEFAULT_MIN_PRESENCE_SECONDS,
    pass_trace: bool = False,
    trace_overlap: float = 0.0,
) -> dict[str, float | int | bool | str]:
    """
    Criterio de pass para la batería.

    ``evaluable``: % de frames evaluables que aciertan (recomendado vs unknown).
    ``presence``: ≥1 acierto evaluable por segundo en X% de los segundos de la acción
                  (alineado con "¿llevaba objeto en esa ventana?").
    ``trace``: traza práctica (2 s confirmar objeto, 2 s sin ver → libre); solape con GT.
    ``all``: todos los frames muestreados (penaliza mucho unknown / pose).
    """
    metric = (pass_metric or DEFAULT_PASS_METRIC).strip().lower()
    pass_all = coverage_all >= min_coverage
    eval_ok = n_evaluable_frames >= int(min_evaluable_frames)
    pass_eval = eval_ok and coverage_evaluable >= min_coverage
    pass_presence = (
        int(n_seconds_with_match) >= int(min_presence_seconds)
        and float(presence_sec_rate) >= float(min_presence_sec_rate)
    )
    if metric == "all":
        primary = pass_all
        basis = "all_frames"
    elif metric == "presence":
        primary = pass_presence
        basis = "presence"
    elif metric == "trace":
        primary = bool(pass_trace)
        basis = "trace"
    else:
        primary = pass_eval
        basis = "evaluable" if eval_ok else "evaluable_insufficient"
    return {
        "pass": primary,
        "pass_all_frames": pass_all,
        "pass_evaluable": pass_eval,
        "pass_presence": pass_presence,
        "pass_trace": bool(pass_trace),
        "pass_basis": basis,
        "evaluable_sufficient": eval_ok,
    }


def action_coverage_stats(
    frame_labels: list[tuple[str, str]],
    category_id: int,
) -> dict[str, float | int]:
    n_match = 0
    n_evaluable = 0
    n_match_evaluable = 0
    for ll, rr in frame_labels:
        if frame_matches_category(ll, rr, category_id):
            n_match += 1
        if frame_evaluable_for_category(ll, rr, category_id):
            n_evaluable += 1
            if frame_matches_category(ll, rr, category_id):
                n_match_evaluable += 1
    n = len(frame_labels)
    return {
        "n_frames": n,
        "n_match": n_match,
        "coverage_all_frames": n_match / n if n else 0.0,
        "n_evaluable_frames": n_evaluable,
        "n_match_evaluable": n_match_evaluable,
        "coverage_evaluable": (
            n_match_evaluable / n_evaluable if n_evaluable else 0.0
        ),
    }


def frame_matches_category(
    left_label: str | None,
    right_label: str | None,
    category_id: int,
) -> bool:
    ll = left_label or "unknown"
    rr = right_label or "unknown"
    if category_id == 1:
        return ll == "holding"
    if category_id == 2:
        return rr == "holding"
    if category_id == 10:
        return ll == "empty"
    if category_id == 11:
        return rr == "empty"
    if category_id == 3:
        return ll == "holding" and rr == "holding"
    if category_id == 12:
        return ll == "empty" and rr == "empty"
    return False


@dataclass
class GpuSample:
    ts: float
    gpu_index: int
    mem_used_mb: float
    mem_total_mb: float
    util_gpu_pct: float
    util_mem_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "gpu_index": self.gpu_index,
            "mem_used_mb": self.mem_used_mb,
            "mem_total_mb": self.mem_total_mb,
            "util_gpu_pct": self.util_gpu_pct,
            "util_mem_pct": self.util_mem_pct,
        }


class GpuMonitor:
    """Poll nvidia-smi in a background thread."""

    def __init__(self, interval_s: float = 2.0, gpu_index: int = 0) -> None:
        self.interval_s = interval_s
        self.gpu_index = gpu_index
        self.samples: list[GpuSample] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll_once(self) -> GpuSample | None:
        cmd = [
            "nvidia-smi",
            f"--id={self.gpu_index}",
            "--query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory",
            "--format=csv,noheader,nounits",
        ]
        try:
            out = subprocess.check_output(cmd, text=True, timeout=10).strip()
        except (subprocess.SubprocessError, FileNotFoundError):
            return None
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            return None
        return GpuSample(
            ts=time.time(),
            gpu_index=self.gpu_index,
            mem_used_mb=float(parts[0]),
            mem_total_mb=float(parts[1]),
            util_gpu_pct=float(parts[2]),
            util_mem_pct=float(parts[3]),
        )

    def _run(self) -> None:
        while not self._stop.is_set():
            sample = self._poll_once()
            if sample is not None:
                self.samples.append(sample)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 5)
            self._thread = None

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {"n_samples": 0}
        used = [s.mem_used_mb for s in self.samples]
        util = [s.util_gpu_pct for s in self.samples]
        return {
            "n_samples": len(self.samples),
            "mem_used_mb_mean": sum(used) / len(used),
            "mem_used_mb_max": max(used),
            "util_gpu_pct_mean": sum(util) / len(util),
            "util_gpu_pct_max": max(util),
        }


class TeeLogger:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = log_path.open("a", encoding="utf-8")

    def log(self, msg: str) -> None:
        line = msg.rstrip()
        print(line, flush=True)
        self._file.write(line + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def format_duration_human(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "n/d"
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60.0:.1f} min"
    h = int(seconds // 3600)
    m = int(round((seconds % 3600) / 60.0))
    return f"{h} h {m} min ({seconds / 3600.0:.2f} h)"


def unique_video_paths(clips: list[dict]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for clip in clips:
        p = Path(str(clip.get("path", ""))).expanduser()
        if not p.is_file():
            continue
        key = str(p.resolve())
        if key in seen:
            continue
        seen.add(key)
        out.append(p.resolve())
    return out


def video_frame_count(path: Path) -> tuple[int, float]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0, 12.0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 12.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    return n, fps


def clips_needing_yolo_pose_cache(
    paths: list[Path], pose_cfg: dict | None
) -> list[Path]:
    from handobj.io.pose_yolo26 import cache_paths_for_video, yolo_n_persons_path_for_video

    need: list[Path] = []
    for p in paths:
        npy, _ = cache_paths_for_video(p, pose_cfg)
        n_persons = yolo_n_persons_path_for_video(p, pose_cfg)
        if npy.is_file() and n_persons.is_file():
            continue
        need.append(p)
    return need


def benchmark_yolo_ms_per_video_frame(
    video_path: Path,
    *,
    pose_cfg: dict | None = None,
    sample_frames: int = 24,
    log: Callable[[str], None] | None = None,
) -> float:
    from handobj.io.pose_yolo26 import resolve_yolo_model_path
    from pose_video_infer import infer_poses_from_video

    video_path = video_path.expanduser().resolve()
    model = resolve_yolo_model_path(pose_cfg)
    n = max(8, int(sample_frames))
    t0 = time.perf_counter()
    infer_poses_from_video(
        video_path,
        model,
        max_frames=n,
        device=(pose_cfg or {}).get("device", 0),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_pf = elapsed_ms / n
    if log:
        log(
            f"  YOLO benchmark {video_path.name}: {n} frames → {ms_pf:.1f} ms/frame (video)"
        )
    return ms_pf


def count_planned_frames(
    clips: list[dict],
    sample_fps: float,
    *,
    only_eval_categories: bool = True,
) -> tuple[int, int, int]:
    """Returns (n_actions, n_skipped_actions, n_frames_estimate)."""
    import cv2

    n_actions = 0
    n_skip = 0
    n_frames = 0
    for clip in clips:
        path = Path(str(clip.get("path", ""))).expanduser()
        if not path.is_file():
            continue
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 12.0
        n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        cap.release()
        for act in clip.get("actions") or []:
            cat = int(act.get("categories", act.get("category", -1)))
            if only_eval_categories and cat not in HOI_EVAL_CATEGORY_IDS:
                n_skip += 1
                continue
            try:
                t0 = parse_time_label(act["start"])
                t1 = parse_time_label(act["end"])
            except (KeyError, ValueError):
                n_skip += 1
                continue
            if t1 < t0:
                n_skip += 1
                continue
            n_actions += 1
            from handobj.io.session_loader import subsample_video_frame_indices

            i0 = max(0, int(t0 * fps))
            i1 = min(n_vid - 1, int(t1 * fps)) if n_vid else 0
            if i1 < i0:
                continue
            idxs = subsample_video_frame_indices(i1 - i0 + 1, fps, sample_fps=sample_fps)
            n_frames += len(idxs)
    return n_actions, n_skip, n_frames


def benchmark_one_frame_ms(
    video_path: Path,
    sample_fps: float,
    *,
    log: Callable[[str], None] | None = None,
) -> tuple[float, float]:
    """
    Warmup + timed analyze on ~1 frame. Returns (warmup_ms, steady_ms_per_frame).
    Uses second inference pass if first is much slower (model load).
    """
    from handobj.config import load_config
    from handobj.io.session_loader import load_video_clip
    from handobj.judges import hoi_detr_judge
    from handobj.pipeline import analyze_session

    video_path = video_path.expanduser().resolve()
    cfg_full = load_config()
    clip = load_video_clip(
        video_path, video_sample_fps=sample_fps, config=cfg_full
    )
    if not clip.frames:
        raise RuntimeError(f"No frames loaded for {video_path}")
    sub = clip.frames[: min(3, len(clip.frames))]
    clip_sub = type(clip)(
        session_id=clip.session_id,
        session_dir=clip.session_dir,
        frames=sub,
        export_fps=clip.export_fps,
        dense_poses_by_chunk=clip.dense_poses_by_chunk,
    )
    cfg = _hoi_only_config(cfg_full)

    t0 = time.perf_counter()
    analyze_session(clip_sub, config=cfg, use_hoi_detr=True, use_vlm=False, use_owlvit=False)
    first_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    analyze_session(clip_sub, config=cfg, use_hoi_detr=True, use_vlm=False, use_owlvit=False)
    second_ms = (time.perf_counter() - t1) * 1000.0

    per_frame_1 = first_ms / max(1, len(sub))
    per_frame_2 = second_ms / max(1, len(sub))
    steady = per_frame_2
    if log:
        log(
            f"  benchmark {video_path.name}: warmup_total={first_ms:.0f}ms "
            f"second_pass={second_ms:.0f}ms (~{steady:.1f} ms/frame @ {len(sub)} frames)"
        )
    hoi_detr_judge.shutdown()
    return per_frame_1, steady


def _hoi_only_config(cfg: dict) -> dict:
    import copy

    out = copy.deepcopy(cfg)
    judges = dict(out.get("judges") or {})
    for name in ("heuristic", "owlvit", "vlm"):
        j = dict(judges.get(name) or {})
        j["enabled"] = False
        judges[name] = j
    hoi = dict(judges.get("hoi_detr") or {})
    hoi["enabled"] = True
    judges["hoi_detr"] = hoi
    out["judges"] = judges
    loader = dict(out.get("loader") or {})
    out["loader"] = loader
    return out