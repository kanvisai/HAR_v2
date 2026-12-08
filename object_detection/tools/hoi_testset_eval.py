#!/usr/bin/env python3
"""
Evalúa un testset etiquetado contra el pipeline HOI-DETR (mismo comportamiento que el visor Tk).

  cd object_detection
  ../har/.venv/bin/python3 tools/hoi_testset_eval.py preflight --testset /path/testset.json
  ../har/.venv/bin/python3 tools/hoi_testset_eval.py run \\
      --testset /path/testset.json --out /path/results \\
      --sample-fps 12,6,3 --min-coverage 0.70

Paralelismo: el worker HOI-DETR usa una sola GPU; ejecutar acciones en paralelo suele empeorar
tiempo total y aumentar OOM. Este script corre en secuencial.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from handobj.config import load_config
from handobj.eval.action_diagnostics import summarize_action_analysis
from handobj.eval.testset_hoi import (
    DEFAULT_MIN_EVALUABLE_FRAMES,
    DEFAULT_MIN_PRESENCE_SEC_RATE,
    DEFAULT_MIN_PRESENCE_SECONDS,
    DEFAULT_MIN_TRACE_OVERLAP,
    DEFAULT_PASS_METRIC,
    HOI_EVAL_CATEGORY_IDS,
    TeeLogger,
    GpuMonitor,
    benchmark_one_frame_ms,
    benchmark_yolo_ms_per_video_frame,
    category_map_from_testset,
    clips_needing_yolo_pose_cache,
    count_planned_frames,
    format_duration_human,
    unique_video_paths,
    video_frame_count,
    clip_multi_person_in_any_action,
    DEFAULT_EVAL_MIN_COVERAGE,
    DEFAULT_EVAL_MIN_COVERAGE_STRICT,
    action_coverage_stats,
    action_presence_stats,
    frame_matches_category,
    load_testset,
    parse_time_label,
    resolve_action_pass,
)
from handobj.io.session_loader import load_video_clip
from handobj.temporal.practical_trace import (
    action_trace_pass_stats,
    infer_session_practical_trace,
)
from handobj.judges import hoi_detr_judge
from handobj.io.pose_yolo26 import cache_paths_for_video, yolo_pose_available
from handobj.io.yolo_weights import ensure_yolo_pose_assets
from handobj.pipeline import analyze_session


def _merge_pose_cli(cfg: dict, args: argparse.Namespace | None) -> dict:
    out = copy.deepcopy(cfg)
    pose = dict(out.get("pose_infer") or {})
    if args is None:
        out["pose_infer"] = pose
        return out
    if getattr(args, "yolo_model", ""):
        pose["model_pt"] = str(args.yolo_model)
    if getattr(args, "yolo_engine", ""):
        pose["model_engine"] = str(args.yolo_engine)
    if getattr(args, "yolo_imgsz", None):
        pose["imgsz"] = int(args.yolo_imgsz)
    out["pose_infer"] = pose
    return out


def _video_has_poses_or_yolo(video: Path, cfg: dict) -> bool:
    video = video.expanduser().resolve()
    parent = video.parent
    if (parent / f"{video.stem}_poses_full.npy").is_file():
        return True
    cached, _ = cache_paths_for_video(video, cfg.get("pose_infer"))
    if cached.is_file():
        return True
    for name in ("poses_full.npy", "merged.npy"):
        if (parent / name).is_file():
            return True
    pose = cfg.get("pose_infer") or {}
    if bool(pose.get("enabled", True)):
        ok, _ = yolo_pose_available(pose)
        return ok
    return False


def _add_yolo_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--yolo-model",
        default="",
        help="YOLO26s-pose .pt (override config/env)",
    )
    parser.add_argument(
        "--yolo-engine",
        default="",
        help="TensorRT .engine (faster infer)",
    )
    parser.add_argument("--yolo-imgsz", type=int, default=640)


def _hoi_only_config(cfg: dict, sample_fps: float) -> dict:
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
    loader["video_sample_fps"] = sample_fps
    loader["export_fps"] = sample_fps
    out["loader"] = loader
    return out


def _subset_clip(clip, frames):
    return type(clip)(
        session_id=clip.session_id,
        session_dir=clip.session_dir,
        frames=frames,
        export_fps=clip.export_fps,
        dense_poses_by_chunk=clip.dense_poses_by_chunk,
    )


def _frames_in_action(clip, t0_s: float, t1_s: float):
    out = []
    for fr in clip.frames:
        t = fr.ts_ms / 1000.0
        if t0_s - 1e-6 <= t <= t1_s + 1e-6:
            out.append(fr)
    return out


def _aggregate_summary(rows: list[dict]) -> dict:
    by_cat: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("skipped"):
            continue
        by_cat[int(r["category_gt"])].append(r)
    per_cat = {}
    for cat, items in sorted(by_cat.items()):
        passed = sum(1 for x in items if x.get("pass"))
        pev = sum(1 for x in items if x.get("pass_evaluable"))
        p70 = sum(1 for x in items if x.get("pass_strict_70"))
        p50 = sum(1 for x in items if x.get("pass_default_50"))
        per_cat[str(cat)] = {
            "n_actions": len(items),
            "n_pass": passed,
            "accuracy": passed / len(items) if items else 0.0,
            "n_pass_evaluable": pev,
            "accuracy_evaluable": pev / len(items) if items else 0.0,
            "n_pass_strict_70": p70,
            "n_pass_default_50": p50,
            "mean_coverage": sum(x["coverage"] for x in items) / len(items),
            "mean_coverage_evaluable": sum(
                x.get("coverage_evaluable", 0) for x in items
            )
            / len(items),
            "mean_ms_per_frame": sum(x["ms_per_frame"] for x in items) / len(items),
        }
    evaluated = [r for r in rows if not r.get("skipped")]
    n_pass = sum(1 for r in evaluated if r.get("pass"))
    return {
        "n_actions_evaluated": len(evaluated),
        "n_actions_skipped": sum(1 for r in rows if r.get("skipped")),
        "n_pass": n_pass,
        "accuracy": n_pass / len(evaluated) if evaluated else 0.0,
        "n_pass_evaluable": sum(1 for r in evaluated if r.get("pass_evaluable")),
        "accuracy_evaluable": (
            sum(1 for r in evaluated if r.get("pass_evaluable")) / len(evaluated)
            if evaluated
            else 0.0
        ),
        "n_pass_strict_70": sum(1 for r in evaluated if r.get("pass_strict_70")),
        "n_pass_default_50": sum(1 for r in evaluated if r.get("pass_default_50")),
        "per_category": per_cat,
    }


def cmd_preflight(args: argparse.Namespace) -> int:
    testset_path = Path(args.testset).expanduser().resolve()
    logger = TeeLogger(Path(args.log or testset_path.parent / "hoi_testset_preflight.log"))
    try:
        logger.log(f"Preflight testset: {testset_path}")
        if not testset_path.is_file():
            logger.log("ERROR: testset file not found")
            return 1
        data = load_testset(testset_path)
        cat_map = category_map_from_testset(data)
        clips = data["clips"]
        logger.log(f"  clips: {len(clips)}")
        logger.log(f"  category defs in file: {len(cat_map)}")

        missing_paths: list[str] = []
        missing_poses: list[str] = []
        n_actions = 0
        n_eval_actions = 0
        bad_times: list[str] = []
        unknown_cats: set[int] = set()

        cfg = _merge_pose_cli(load_config(), args)
        pose_infer = cfg.get("pose_infer") or {}

        for i, clip in enumerate(clips):
            p = Path(str(clip.get("path", ""))).expanduser()
            if not p.is_file():
                missing_paths.append(str(clip.get("path")))
            elif not _video_has_poses_or_yolo(p, cfg):
                missing_poses.append(str(p))

            for j, act in enumerate(clip.get("actions") or []):
                n_actions += 1
                cat = int(act.get("categories", act.get("category", -1)))
                if cat not in cat_map and cat not in unknown_cats:
                    unknown_cats.add(cat)
                if cat in HOI_EVAL_CATEGORY_IDS:
                    n_eval_actions += 1
                try:
                    t0 = parse_time_label(act["start"])
                    t1 = parse_time_label(act["end"])
                    if t1 < t0:
                        bad_times.append(f"clip[{i}] action[{j}] end<start")
                except (KeyError, ValueError) as exc:
                    bad_times.append(f"clip[{i}] action[{j}]: {exc}")

        logger.log(f"  total actions: {n_actions}, HOI-evaluable: {n_eval_actions}")
        if missing_paths:
            logger.log(f"ERROR: {len(missing_paths)} missing video paths (first 3):")
            for x in missing_paths[:3]:
                logger.log(f"    {x}")
        yolo_ok, yolo_msg = yolo_pose_available(pose_infer)
        logger.log(f"  YOLO26 pose infer: {yolo_ok} ({yolo_msg})")

        if not getattr(args, "skip_yolo_setup", False):
            try:
                logger.log("  YOLO setup (pt→onnx→engine) if missing…")
                w = ensure_yolo_pose_assets(
                    imgsz=int(pose_infer.get("imgsz", 640)),
                    device=pose_infer.get("device", 0),
                    log=logger.log,
                )
                pose_infer["model_pt"] = w["model_pt"]
                pose_infer["model_engine"] = w["model_engine"]
                cfg["pose_infer"] = pose_infer
                yolo_ok, yolo_msg = yolo_pose_available(pose_infer)
            except Exception as exc:
                logger.log(f"ERROR: YOLO weights setup failed: {exc}")
                yolo_ok = False

        if missing_poses:
            logger.log(f"ERROR: {len(missing_poses)} videos sin npy ni YOLO (first 3):")
            for x in missing_poses[:3]:
                logger.log(f"    {x}")
        if bad_times:
            logger.log(f"ERROR: bad action times: {bad_times[:5]}")
        if unknown_cats:
            logger.log(f"WARN: category ids sin entrada en 'categories': {sorted(unknown_cats)}")

        hoi_cfg = (cfg.get("judges") or {}).get("hoi_detr") or {}
        hoi_ok = hoi_detr_judge.available(hoi_cfg)
        logger.log(f"  HOI-DETR available: {hoi_ok}")
        if not hoi_ok:
            logger.log(f"    paths: {hoi_detr_judge.resolve_paths(hoi_cfg)}")

        gpu_mon = GpuMonitor(interval_s=1.0)
        gpu_mon.start()
        time.sleep(1.2)
        gpu_mon.stop()
        gsum = gpu_mon.summary()
        if gsum.get("n_samples"):
            logger.log(
                f"  GPU mem ~{gsum['mem_used_mb_mean']:.0f}/{gsum.get('mem_total_mb', 0):.0f} MB "
                f"(util {gsum['util_gpu_pct_mean']:.0f}%)"
            )
        else:
            logger.log("  WARN: nvidia-smi no disponible")

        sample_fps_list = [float(x) for x in args.sample_fps.split(",")]
        unique_videos = unique_video_paths(clips)
        need_yolo = clips_needing_yolo_pose_cache(unique_videos, pose_infer)
        yolo_ms_video: float | None = None
        yolo_cache_s: float | None = None
        bench_path = unique_videos[0] if unique_videos else None

        if bench_path and yolo_ok and need_yolo:
            try:
                yolo_ms_video = benchmark_yolo_ms_per_video_frame(
                    bench_path, pose_cfg=pose_infer, log=logger.log
                )
                yolo_frames_total = sum(
                    video_frame_count(p)[0] for p in need_yolo
                )
                yolo_cache_s = (yolo_frames_total * yolo_ms_video) / 1000.0
                logger.log(
                    f"  YOLO cache pendiente: {len(need_yolo)} clips, "
                    f"~{yolo_frames_total} frames vídeo → "
                    f"{format_duration_human(yolo_cache_s)}"
                )
            except Exception as exc:
                logger.log(f"  YOLO benchmark falló: {exc}")
        elif not need_yolo:
            logger.log(
                f"  YOLO pose cache: OK en {len(unique_videos)} clips (sin coste extra)"
            )
            yolo_cache_s = 0.0

        hoi_ms_pf: float | None = None
        if bench_path and hoi_ok:
            try:
                mid_fps = sample_fps_list[len(sample_fps_list) // 2]
                _, hoi_ms_pf = benchmark_one_frame_ms(
                    bench_path, mid_fps, log=logger.log
                )
            except Exception as exc:
                logger.log(f"  HOI benchmark falló: {exc}")

        estimates = []
        hoi_total_s = 0.0
        hoi_frames_total = 0
        yolo_video_frames_pending = sum(
            video_frame_count(p)[0] for p in need_yolo
        )
        for fps in sample_fps_list:
            n_act, n_skip, n_frames = count_planned_frames(
                clips, fps, only_eval_categories=True
            )
            hoi_frames_total += n_frames
            ms_pf = hoi_ms_pf
            est_s = (n_frames * ms_pf) / 1000.0 if ms_pf and n_frames else None
            if est_s:
                hoi_total_s += est_s
            estimates.append(
                {
                    "sample_fps": fps,
                    "n_eval_actions": n_act,
                    "n_skipped_actions": n_skip,
                    "n_frames_estimate": n_frames,
                    "ms_per_frame_estimate": ms_pf,
                    "wall_time_estimate_s": est_s,
                    "wall_time_estimate_human": format_duration_human(est_s),
                }
            )
            logger.log(
                f"  HOI @ {fps} fps: ~{n_frames} frames, {n_act} acciones → "
                f"{format_duration_human(est_s)}"
                + (f" ({ms_pf:.1f} ms/frame)" if ms_pf else " (sin benchmark)")
            )

        hoi_avg_ms: float | None = hoi_ms_pf
        if hoi_avg_ms is None and hoi_frames_total > 0 and hoi_total_s > 0:
            hoi_avg_ms = (hoi_total_s * 1000.0) / hoi_frames_total

        experiment_total_s: float | None = None
        if yolo_cache_s is not None and hoi_ms_pf is not None:
            experiment_total_s = float(yolo_cache_s) + hoi_total_s

        logger.log("")
        logger.log("========== ESTIMACIÓN EXPERIMENTO COMPLETO ==========")
        logger.log(
            f"  Frames HOI a procesar (suma pasadas {args.sample_fps}): "
            f"{hoi_frames_total:,}".replace(",", ".")
        )
        if hoi_avg_ms is not None:
            logger.log(
                f"  Tiempo medio estimado HOI: {hoi_avg_ms:.1f} ms/frame "
                f"(pipeline analyze_session, tras cache pose)"
            )
        else:
            logger.log("  Tiempo medio HOI: n/d (benchmark falló)")
        if yolo_video_frames_pending > 0 and yolo_ms_video is not None:
            logger.log(
                f"  Frames vídeo YOLO (cache pendiente): {yolo_video_frames_pending:,} "
                f"@ {yolo_ms_video:.1f} ms/frame vídeo".replace(",", ".")
            )
        logger.log(
            f"  Batería fps: {args.sample_fps}  "
            f"({len(sample_fps_list)} pasadas HOI)"
        )
        logger.log(
            f"  YOLO pose (1× por clip sin cache): "
            f"{format_duration_human(yolo_cache_s)}"
        )
        logger.log(f"  HOI suma {len(sample_fps_list)} pasadas: {format_duration_human(hoi_total_s)}")
        logger.log(
            f"  TOTAL aproximado: {format_duration_human(experiment_total_s)}"
        )
        if experiment_total_s is None:
            logger.log(
                "  (TOTAL n/d si falló benchmark YOLO u HOI; revisa errores arriba)"
            )
        logger.log("===================================================")

        report = {
            "testset": str(testset_path),
            "n_clips": len(clips),
            "n_actions": n_actions,
            "n_eval_actions": n_eval_actions,
            "missing_videos": len(missing_paths),
            "missing_poses": len(missing_poses),
            "hoi_available": hoi_ok,
            "yolo_pose_available": yolo_ok,
            "yolo_pose_model": yolo_msg,
            "pose_infer": pose_infer,
            "gpu": gsum,
            "estimates": estimates,
            "hoi_total_frames_all_passes": hoi_frames_total,
            "hoi_avg_ms_per_frame": hoi_avg_ms,
            "yolo_video_frames_pending": yolo_video_frames_pending,
            "yolo_ms_per_video_frame": yolo_ms_video,
            "yolo_cache_estimate_s": yolo_cache_s,
            "yolo_cache_estimate_human": format_duration_human(yolo_cache_s),
            "hoi_ms_per_analyzed_frame": hoi_ms_pf,
            "hoi_total_all_passes_s": hoi_total_s if hoi_ms_pf else None,
            "hoi_total_all_passes_human": format_duration_human(
                hoi_total_s if hoi_ms_pf else None
            ),
            "experiment_total_estimate_s": experiment_total_s,
            "experiment_total_estimate_human": format_duration_human(
                experiment_total_s
            ),
            "n_unique_videos": len(unique_videos),
            "n_videos_need_yolo_cache": len(need_yolo),
        }
        out_path = Path(args.out).expanduser().resolve() if args.out else testset_path.parent / "preflight_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.log(f"Preflight report → {out_path}")

        ok = (
            not missing_paths
            and not bad_times
            and hoi_ok
            and not missing_poses
            and yolo_ok
        )
        return 0 if ok else 2
    finally:
        logger.close()
        hoi_detr_judge.shutdown()


def cmd_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    logger = TeeLogger(log_path)
    testset_path = Path(args.testset).expanduser().resolve()
    min_coverage = float(args.min_coverage)
    pass_metric = str(getattr(args, "pass_metric", DEFAULT_PASS_METRIC))
    min_evaluable_frames = int(
        getattr(args, "min_evaluable_frames", DEFAULT_MIN_EVALUABLE_FRAMES)
    )
    min_presence_sec_rate = float(
        getattr(args, "min_presence_sec_rate", DEFAULT_MIN_PRESENCE_SEC_RATE)
    )
    min_presence_seconds = int(
        getattr(args, "min_presence_seconds", DEFAULT_MIN_PRESENCE_SECONDS)
    )
    min_trace_overlap = float(
        getattr(args, "min_trace_overlap", DEFAULT_MIN_TRACE_OVERLAP)
    )
    sample_fps_list = [float(x.strip()) for x in args.sample_fps.split(",") if x.strip()]
    max_clips = int(args.debug_max_clips) if args.debug else 10**9
    max_actions = int(args.debug_max_actions) if args.debug else 10**9

    try:
        logger.log(
            f"RUN testset={testset_path} out={out_dir} debug={args.debug} "
            f"pass_metric={pass_metric} min_evaluable_frames={min_evaluable_frames} "
            f"min_presence_sec_rate={min_presence_sec_rate}"
        )
        data = load_testset(testset_path)
        cat_map = category_map_from_testset(data)
        clips = data["clips"]
        if args.debug:
            logger.log(f"  DEBUG limits: max_clips={max_clips} max_actions={max_actions}")

        base_cfg = _merge_pose_cli(load_config(), args)
        ptrace_cfg = dict(base_cfg.get("practical_trace") or {})
        yolo_ok, yolo_msg = yolo_pose_available(base_cfg.get("pose_infer") or {})
        logger.log(f"  YOLO pose: {yolo_ok} ({yolo_msg})")

        gpu_log_path = out_dir / "gpu_samples.jsonl"
        gpu_mon = GpuMonitor(interval_s=float(args.gpu_poll_s))
        gpu_mon.start()

        exit_code = 0
        for sample_fps in sample_fps_list:
            logger.log(f"=== sample_fps={sample_fps} ===")
            cfg = _hoi_only_config(base_cfg, sample_fps)
            rows: list[dict] = []
            detail_actions: list[dict] = []
            clip_cache: dict[tuple[str, float], object] = {}

            actions_done = 0
            clips_done = 0

            for ci, clip_spec in enumerate(clips):
                if clips_done >= max_clips:
                    break
                vpath = Path(str(clip_spec.get("path", ""))).expanduser().resolve()
                clip_key = (str(vpath), sample_fps)
                try:
                    if clip_key not in clip_cache:
                        logger.log(f"Loading clip [{ci+1}/{len(clips)}] {vpath.name} @ {sample_fps}fps")
                        clip_cache[clip_key] = load_video_clip(
                            vpath,
                            video_sample_fps=sample_fps,
                            config=cfg,
                        )
                    clip_full = clip_cache[clip_key]
                except Exception as exc:
                    logger.log(f"  SKIP clip load error: {exc}")
                    exit_code = 2
                    clips_done += 1
                    continue

                clips_done += 1
                max_persons = int(
                    (cfg.get("pose_infer") or {}).get("max_persons_per_frame", 1)
                )
                skip_clip, peak_p, trig_ai = clip_multi_person_in_any_action(
                    clip_full.frames,
                    clip_spec.get("actions") or [],
                    frame_ts_s=lambda fr: fr.ts_ms / 1000.0,
                    max_persons=max_persons,
                )
                if skip_clip:
                    logger.log(
                        f"  SKIP clip {vpath.name}: >{max_persons} persona(s) YOLO "
                        f"(pico={peak_p}, acción índice {trig_ai})"
                    )
                    for ai, act in enumerate(clip_spec.get("actions") or []):
                        cat = int(act.get("categories", act.get("category", -1)))
                        row_base = {
                            "clip_path": str(vpath),
                            "clip_index": ci,
                            "action_index": ai,
                            "category_gt": cat,
                            "category_name": (cat_map.get(cat) or {}).get("name", ""),
                            "container_gt": act.get("container"),
                            "sample_fps": sample_fps,
                            "skipped": True,
                            "skip_reason": "multi_person_in_clip",
                            "yolo_person_peak": peak_p,
                            "multi_person_trigger_action": trig_ai,
                            "pass": None,
                            "coverage": None,
                        }
                        rows.append(row_base)
                    continue

                for ai, act in enumerate(clip_spec.get("actions") or []):
                    if actions_done >= max_actions:
                        break
                    cat = int(act.get("categories", act.get("category", -1)))
                    row_base = {
                        "clip_path": str(vpath),
                        "clip_index": ci,
                        "action_index": ai,
                        "category_gt": cat,
                        "category_name": (cat_map.get(cat) or {}).get("name", ""),
                        "container_gt": act.get("container"),
                        "sample_fps": sample_fps,
                    }
                    if cat not in HOI_EVAL_CATEGORY_IDS:
                        row = {
                            **row_base,
                            "skipped": True,
                            "skip_reason": "category_not_hoi_evaluable",
                            "pass": None,
                            "coverage": None,
                        }
                        rows.append(row)
                        continue

                    try:
                        t0 = parse_time_label(act["start"])
                        t1 = parse_time_label(act["end"])
                    except (KeyError, ValueError) as exc:
                        rows.append(
                            {
                                **row_base,
                                "skipped": True,
                                "skip_reason": f"bad_time: {exc}",
                            }
                        )
                        continue

                    frames = _frames_in_action(clip_full, t0, t1)
                    if not frames:
                        rows.append(
                            {
                                **row_base,
                                "skipped": True,
                                "skip_reason": "no_frames_in_range",
                                "start_s": t0,
                                "end_s": t1,
                            }
                        )
                        continue

                    sub = _subset_clip(clip_full, frames)
                    t_wall0 = time.perf_counter()
                    try:
                        analysis = analyze_session(
                            sub,
                            config=cfg,
                            use_hoi_detr=True,
                            use_vlm=False,
                            use_owlvit=False,
                        )
                    except Exception as exc:
                        logger.log(f"  FAIL {vpath.name} action {ai} cat={cat}: {exc}")
                        rows.append(
                            {
                                **row_base,
                                "skipped": True,
                                "skip_reason": f"analyze_error: {exc}",
                                "start_s": t0,
                                "end_s": t1,
                            }
                        )
                        exit_code = 2
                        actions_done += 1
                        continue
                    wall_s = time.perf_counter() - t_wall0
                    actions_done += 1

                    frame_rows = []
                    frame_label_pairs: list[tuple[str, str]] = []
                    frame_timestamps_s: list[float] = []
                    for af in analysis.frames:
                        ll = af.left.label if af.left else "unknown"
                        rr = af.right.label if af.right else "unknown"
                        l_reason = (af.left.reason if af.left else "") or ""
                        r_reason = (af.right.reason if af.right else "") or ""
                        hoi_l = (
                            (af.left.judges or {}).get("hoi_detr").label
                            if af.left and (af.left.judges or {}).get("hoi_detr")
                            else ""
                        )
                        hoi_r = (
                            (af.right.judges or {}).get("hoi_detr").label
                            if af.right and (af.right.judges or {}).get("hoi_detr")
                            else ""
                        )
                        ok = frame_matches_category(ll, rr, cat)
                        frame_label_pairs.append((ll, rr))
                        frame_timestamps_s.append(af.frame.ts_ms / 1000.0)
                        frame_rows.append(
                            {
                                "ts_s": round(af.frame.ts_ms / 1000.0, 3),
                                "video_frame": getattr(
                                    af.frame, "video_frame_index", af.frame.pose_index
                                ),
                                "left": ll,
                                "right": rr,
                                "left_reason": l_reason,
                                "right_reason": r_reason,
                                "hoi_left": hoi_l,
                                "hoi_right": hoi_r,
                                "match": ok,
                            }
                        )
                    n_frames = len(frame_rows)
                    cov_stats = action_coverage_stats(frame_label_pairs, cat)
                    pres_stats = action_presence_stats(
                        frame_label_pairs,
                        frame_timestamps_s,
                        category_id=cat,
                        start_s=t0,
                        end_s=t1,
                    )
                    trace_segs = infer_session_practical_trace(
                        analysis.frames, ptrace_cfg
                    )
                    trace_stats = action_trace_pass_stats(
                        trace_segs,
                        category_id=cat,
                        start_s=t0,
                        end_s=t1,
                        min_overlap=min_trace_overlap,
                    )
                    n_match = int(cov_stats["n_match"])
                    coverage = float(cov_stats["coverage_all_frames"])
                    coverage_ev = float(cov_stats["coverage_evaluable"])
                    n_evaluable = int(cov_stats["n_evaluable_frames"])
                    n_sec_match = int(pres_stats["n_seconds_with_match"])
                    n_action_sec = int(pres_stats["n_action_seconds"])
                    presence_rate = float(pres_stats["presence_sec_rate"])
                    pass_info = resolve_action_pass(
                        coverage_all=coverage,
                        coverage_evaluable=coverage_ev,
                        n_evaluable_frames=n_evaluable,
                        min_coverage=min_coverage,
                        pass_metric=pass_metric,
                        min_evaluable_frames=min_evaluable_frames,
                        presence_sec_rate=presence_rate,
                        n_seconds_with_match=n_sec_match,
                        min_presence_sec_rate=min_presence_sec_rate,
                        min_presence_seconds=min_presence_seconds,
                        pass_trace=bool(trace_stats["pass_trace"]),
                        trace_overlap=float(trace_stats["trace_overlap"]),
                    )
                    passed = bool(pass_info["pass"])
                    passed_all = bool(pass_info["pass_all_frames"])
                    passed_evaluable = bool(pass_info["pass_evaluable"])
                    passed_presence = bool(pass_info["pass_presence"])
                    passed_trace = bool(pass_info["pass_trace"])
                    pass_basis = str(pass_info["pass_basis"])
                    passed_strict_70 = coverage >= DEFAULT_EVAL_MIN_COVERAGE_STRICT
                    passed_relaxed_50 = coverage >= DEFAULT_EVAL_MIN_COVERAGE
                    ms_per_frame = (wall_s * 1000.0) / max(1, n_frames)
                    diag = summarize_action_analysis(
                        analysis.frames,
                        category_id=cat,
                        n_match=n_match,
                        coverage=coverage,
                        passed=passed,
                    )
                    lf = diag["label_frac"]
                    logger.log(
                        f"  action clip={vpath.name} cat={cat} "
                        f"{t0:.1f}-{t1:.1f}s frames={n_frames} "
                        f"cov={coverage:.2%} cov_eval={coverage_ev:.2%} "
                        f"(n_eval={n_evaluable}) "
                        f"presence={n_sec_match}/{n_action_sec}s ({presence_rate:.0%}) "
                        f"trace_ov={float(trace_stats['trace_overlap']):.0%} "
                        f"pass={passed} ({pass_basis}) pass_all={passed_all} "
                        f"wall={wall_s:.2f}s ({ms_per_frame:.1f} ms/f)"
                    )
                    logger.log(
                        f"    labels L hold/empty/unk="
                        f"{lf['left']['holding']:.0%}/"
                        f"{lf['left']['empty']:.0%}/"
                        f"{lf['left']['unknown']:.0%}  "
                        f"R="
                        f"{lf['right']['holding']:.0%}/"
                        f"{lf['right']['empty']:.0%}/"
                        f"{lf['right']['unknown']:.0%}  "
                        f"hoi_raw={diag['hoi_raw_holding_frac']:.0%} "
                        f"fused_hold={diag['fused_holding_frac']:.0%}"
                    )
                    if diag["scene_tags_str"]:
                        logger.log(f"    scene_tags: {diag['scene_tags_str']}")
                    for hint in diag.get("interpretation_hints") or []:
                        logger.log(f"    · {hint}")

                    row = {
                        **row_base,
                        "skipped": False,
                        "start_s": t0,
                        "end_s": t1,
                        "duration_s": t1 - t0,
                        "n_frames": n_frames,
                        "n_match": n_match,
                        "n_evaluable_frames": n_evaluable,
                        "coverage": coverage,
                        "coverage_evaluable": coverage_ev,
                        "min_coverage_required": min_coverage,
                        "pass_metric": pass_metric,
                        "pass_basis": pass_basis,
                        "pass": passed,
                        "n_action_seconds": n_action_sec,
                        "n_seconds_with_match": n_sec_match,
                        "presence_sec_rate": presence_rate,
                        "min_presence_sec_rate": min_presence_sec_rate,
                        "pass_all_frames": passed_all,
                        "pass_evaluable": passed_evaluable,
                        "pass_presence": passed_presence,
                        "trace_overlap": float(trace_stats["trace_overlap"]),
                        "trace_overlap_wrong": float(
                            trace_stats["trace_overlap_wrong"]
                        ),
                        "trace_detail": str(trace_stats["trace_detail"]),
                        "pass_trace": passed_trace,
                        "min_trace_overlap": min_trace_overlap,
                        "practical_trace_json": json.dumps(
                            [s.to_dict() for s in trace_segs],
                            ensure_ascii=False,
                        ),
                        "pass_strict_70": passed_strict_70,
                        "pass_default_50": passed_relaxed_50,
                        "wall_time_s": wall_s,
                        "ms_per_frame": ms_per_frame,
                        "left_holding_frac": lf["left"]["holding"],
                        "left_empty_frac": lf["left"]["empty"],
                        "left_unknown_frac": lf["left"]["unknown"],
                        "right_holding_frac": lf["right"]["holding"],
                        "right_empty_frac": lf["right"]["empty"],
                        "right_unknown_frac": lf["right"]["unknown"],
                        "hoi_raw_holding_frac": diag["hoi_raw_holding_frac"],
                        "fused_holding_frac": diag["fused_holding_frac"],
                        "target_unknown_frac": diag["target_unknown_frac"],
                        "scene_tags": diag["scene_tags_str"],
                        "reason_counts": json.dumps(
                            diag["reason_counts"], ensure_ascii=False
                        ),
                        "interpretation_hints": " | ".join(
                            diag.get("interpretation_hints") or []
                        ),
                    }
                    rows.append(row)
                    detail_actions.append(
                        {
                            **row,
                            "frames": frame_rows,
                            "diagnostics": diag,
                        }
                    )
                if actions_done >= max_actions:
                    break

            hoi_detr_judge.shutdown()

            gpu_mon.stop()
            with gpu_log_path.open("a", encoding="utf-8") as gf:
                for s in gpu_mon.samples:
                    gf.write(json.dumps(s.to_dict()) + "\n")

            summary = _aggregate_summary(rows)
            summary["sample_fps"] = sample_fps
            summary["min_coverage"] = min_coverage
            summary["pass_metric"] = pass_metric
            summary["min_evaluable_frames"] = min_evaluable_frames
            summary["min_presence_sec_rate"] = min_presence_sec_rate
            summary["min_presence_seconds"] = min_presence_seconds
            summary["min_trace_overlap"] = min_trace_overlap
            summary["gpu"] = gpu_mon.summary()

            tag = f"fps{int(sample_fps) if sample_fps == int(sample_fps) else sample_fps}"
            json_path = out_dir / f"results_{tag}.json"
            csv_path = out_dir / f"results_{tag}.csv"
            summary_path = out_dir / f"summary_{tag}.json"

            payload = {
                "testset": str(testset_path),
                "sample_fps": sample_fps,
                "min_coverage": min_coverage,
                "pass_metric": pass_metric,
                "min_evaluable_frames": min_evaluable_frames,
                "min_presence_sec_rate": min_presence_sec_rate,
                "min_presence_seconds": min_presence_seconds,
                "summary": summary,
                "actions": detail_actions,
            }
            json_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            summary_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            fieldnames = [
                "clip_path",
                "clip_index",
                "action_index",
                "category_gt",
                "category_name",
                "skipped",
                "skip_reason",
                "start_s",
                "end_s",
                "n_frames",
                "n_match",
                "n_evaluable_frames",
                "coverage",
                "coverage_evaluable",
                "pass_metric",
                "pass_basis",
                "pass",
                "pass_all_frames",
                "pass_evaluable",
                "n_action_seconds",
                "n_seconds_with_match",
                "presence_sec_rate",
                "pass_presence",
                "trace_overlap",
                "trace_overlap_wrong",
                "trace_detail",
                "pass_trace",
                "min_trace_overlap",
                "wall_time_s",
                "ms_per_frame",
                "sample_fps",
                "left_holding_frac",
                "left_unknown_frac",
                "right_holding_frac",
                "right_unknown_frac",
                "hoi_raw_holding_frac",
                "fused_holding_frac",
                "scene_tags",
                "interpretation_hints",
            ]
            with csv_path.open("w", newline="", encoding="utf-8") as cf:
                w = csv.DictWriter(cf, fieldnames=fieldnames, extrasaction="ignore")
                w.writeheader()
                for r in rows:
                    w.writerow(r)

            hard = [
                r
                for r in rows
                if not r.get("skipped")
                and (r.get("scene_tags") or not r.get("pass"))
            ]
            hard_path = out_dir / f"difficult_scenes_{tag}.csv"
            with hard_path.open("w", newline="", encoding="utf-8") as hf:
                w = csv.DictWriter(hf, fieldnames=fieldnames, extrasaction="ignore")
                w.writeheader()
                for r in hard:
                    w.writerow(r)
            summary["n_difficult_scene_rows"] = len(hard)

            logger.log(
                f"  accuracy @ {sample_fps}fps ({pass_metric}): "
                f"{summary['accuracy']:.2%} "
                f"({summary['n_pass']}/{summary['n_actions_evaluated']})"
            )
            if pass_metric != "all":
                eval_rows = [r for r in rows if not r.get("skipped")]
                if eval_rows:
                    n_all_pass = sum(
                        1 for r in eval_rows if r.get("pass_all_frames")
                    )
                    logger.log(
                        f"  accuracy_all_frames @ {sample_fps}fps: "
                        f"{n_all_pass / len(eval_rows):.2%} "
                        f"({n_all_pass}/{len(eval_rows)})"
                    )
            logger.log(
                f"  wrote {csv_path}, {hard_path} ({len(hard)} filas), "
                f"{json_path}, {summary_path}"
            )
            gpu_mon = GpuMonitor(interval_s=float(args.gpu_poll_s))
            gpu_mon.start()

        logger.log("Done.")
        return exit_code
    finally:
        try:
            gpu_mon.stop()
        except Exception:
            pass
        logger.close()
        hoi_detr_judge.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser(description="HOI-DETR testset evaluation")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preflight", help="Validate testset + GPU + time estimate")
    p_pre.add_argument("--testset", required=True, help="JSON testset path")
    p_pre.add_argument("--out", default="", help="JSON preflight report path")
    p_pre.add_argument("--log", default="", help="Log file path")
    p_pre.add_argument(
        "--sample-fps",
        default="12,6,3",
        help="Comma-separated fps for frame count / ETA",
    )
    _add_yolo_args(p_pre)
    p_pre.add_argument(
        "--skip-yolo-setup",
        action="store_true",
        help="Do not download/export pt→onnx→engine (use existing model_weights)",
    )

    p_run = sub.add_parser("run", help="Run evaluation")
    p_run.add_argument("--testset", required=True)
    p_run.add_argument("--out", required=True, help="Output directory")
    p_run.add_argument(
        "--sample-fps",
        default="12,6,3",
        help="Run full battery at each fps (comma-separated)",
    )
    p_run.add_argument(
        "--min-coverage",
        type=float,
        default=DEFAULT_EVAL_MIN_COVERAGE,
        help="Fraction of frames that must match label (default 0.50)",
    )
    p_run.add_argument(
        "--pass-metric",
        choices=("evaluable", "presence", "trace", "all"),
        default=DEFAULT_PASS_METRIC,
        help=(
            "evaluable=% aciertos en frames evaluables; "
            "presence=≥1 acierto/s en X%% de segundos de la acción; "
            "trace=traza 2s confirm / 2s release vs ventana GT; "
            "all=penaliza unknown."
        ),
    )
    p_run.add_argument(
        "--min-trace-overlap",
        type=float,
        default=DEFAULT_MIN_TRACE_OVERLAP,
        help="Con pass-metric=trace: fracción de la ventana cubierta por el estado comprometido",
    )
    p_run.add_argument(
        "--min-evaluable-frames",
        type=int,
        default=DEFAULT_MIN_EVALUABLE_FRAMES,
        help="Mín. frames evaluables para aplicar pass evaluable (ventanas muy cortas)",
    )
    p_run.add_argument(
        "--min-presence-sec-rate",
        type=float,
        default=DEFAULT_MIN_PRESENCE_SEC_RATE,
        help=(
            "Con pass-metric=presence: fracción de segundos de la acción que deben "
            "tener ≥1 frame evaluable correcto (0.5=mitad; 1.0=~1 hit/seg en todos)."
        ),
    )
    p_run.add_argument(
        "--min-presence-seconds",
        type=int,
        default=DEFAULT_MIN_PRESENCE_SECONDS,
        help="Mín. segundos distintos con al menos un acierto (clip corto)",
    )
    p_run.add_argument("--debug", action="store_true", help="Limit clips/actions")
    p_run.add_argument("--debug-max-clips", type=int, default=2)
    p_run.add_argument("--debug-max-actions", type=int, default=8)
    p_run.add_argument("--gpu-poll-s", type=float, default=2.0)
    _add_yolo_args(p_run)

    args = parser.parse_args()
    if args.command == "preflight":
        return cmd_preflight(args)
    if args.command == "run":
        return cmd_run(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())