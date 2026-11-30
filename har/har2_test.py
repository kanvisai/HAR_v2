#!/usr/bin/env python3
"""
Prueba del filtro pocket v2 (aproximación muñeca → bolsillo) sobre poses_full.npy.

Uso:
  .venv/bin/python3 har2_test.py /ruta/poses_full.npy
  .venv/bin/python3 har2_test.py /ruta/poses_full.npy --json -o eval_pocket_output.json
  .venv/bin/python3 har2_test.py /ruta/poses_full.npy --compare-legacy
  .venv/bin/python3 har2_test.py /ruta/poses_full.npy --interval 2.0 6.0

``hand_to_body`` = True solo si el resultado es COMPATIBLE.
``filter_fp_safe`` = True solo si INCOMPATIBLE (candidato a filtrar FP de robo).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from har_actions.detect import detect, detect_mobility_context, gesture_seconds
from har_actions.pose import fps_and_video, frame_aspect, load_poses, smooth
from pocket_filter.config import hand_to_body_backend, load_pocket_config
from pocket_filter.action_policy import evaluate_pocket_with_policy, load_action_policy_config
from pocket_filter.mix_backend import evaluate_pocket_mix
from pocket_filter.score_fusion import evaluate_pocket_scores
from pocket_filter.io import load_poses_array
from pocket_filter.types import PocketResult, pocket_result_to_dict

ACTION_LABEL_ES: dict[str, str] = {
    "hand_to_body": "Mano al cuerpo",
    "walk": "Caminar",
    "stop": "Parado",
    "arm_swing": "Balanceo de brazo",
    "carry": "Llevar objeto",
    "hand_up": "Mano arriba",
    "turn_torso": "Giro de torso",
    "inconclusive": "Sin acción clara",
}


def _label_action(action_id: str) -> str:
    return ACTION_LABEL_ES.get(action_id, action_id)


def _conf_pct(value: float) -> str:
    return f"{max(0.0, min(1.0, value)) * 100:.0f}%"


def _print_summary(
    *,
    hand_to_body: bool,
    result: PocketResult,
    poses_path: Path,
    fps: float,
    config_path: Path | None = None,
) -> None:
    action_id = result.primary_action or (
        "hand_to_body" if hand_to_body else "inconclusive"
    )
    action_conf = (
        result.primary_action_confidence
        if result.primary_action
        else (result.hand_to_body_confidence if hand_to_body else 0.0)
    )
    label = _label_action(action_id)
    bar = "═" * 52
    print()
    print(bar)
    print(f"  ACCIÓN RECOMENDADA:  {label}")
    print(f"  Confianza:           {_conf_pct(action_conf)}  ({action_conf:.3f})")
    print(bar)
    print()
    alarma = "SÍ — activar hand_to_body" if hand_to_body else "NO"
    tier_es = {"alert": "Alarma", "review": "Revisión", "none": "Ninguna"}.get(
        result.htb_tier, result.htb_tier
    )
    print(f"  Nivel HTB:           {tier_es} ({result.htb_tier})")
    print(f"  Alarma hand_to_body: {alarma}")
    sup = "SÍ — frenar candidato motion" if result.motion_suppress else "NO"
    print(f"  Frenar motion:       {sup}")
    if result.hand_to_body_raw is not None and bool(result.hand_to_body_raw) != hand_to_body:
        raw_note = "sí" if result.hand_to_body_raw else "no"
        print(
            f"  Pocket (sin política): {raw_note}"
            f"  · conf {_conf_pct(result.hand_to_body_confidence)}"
            + (f"  · {result.context_veto}" if result.context_veto else "")
        )
    policy_cfg = load_action_policy_config(config_path)
    gate = policy_cfg.gate_mode if policy_cfg.enabled else "off"
    print(f"  Modo política:     {gate}")
    if result.timestamps_source:
        ts_note = result.timestamps_source
        if result.timestamps_reject:
            ts_note += f" (sidecar descartado: {result.timestamps_reject})"
        print(f"  Tiempo:            {ts_note}")
    print(f"  Clip: {poses_path.name}  ·  {result.n_frames} frames · {fps:.1f} fps")
    if result.intervalo_s[1] > result.intervalo_s[0]:
        t0, t1 = result.intervalo_s
        print(f"  Ventana pico:      {t0:.2f}s → {t1:.2f}s")
    if result.motivo and (hand_to_body or result.hand_to_body_raw):
        print(f"  Motivo geométrico:     {result.motivo}")
    from pocket_filter.hand_to_body_detail import SIDES_ES, build_hand_to_body_detail

    htb = build_hand_to_body_detail(result)
    if htb.get("geom_only_near_body"):
        print("  Nota: geometría «cerca cuerpo» sin arco extender→recoger (no es HTB claro).")
    if htb["arms"] or htb["active"]:
        print(f"  Brazo(s) con arco:     {SIDES_ES.get(htb['sides'], htb['sides'])}")
        print(f"  Confianza clip HTB:    {_conf_pct(htb['clip_confidence'])}")
        for arm in htb["arms"]:
            g = arm["gesture_duration_s"]
            n = arm["near_body_duration_s"]
            g_txt = f"{g:.2f}s" if g is not None else "—"
            n_txt = f"{n:.2f}s" if n is not None else "—"
            print(
                f"    · {arm['wrist_es']}: conf {_conf_pct(arm['confidence'])}  "
                f"extendido→cerca {g_txt}  cerca cuerpo {n_txt}"
            )
    print()


def _optional_npy(path: Path) -> np.ndarray | None:
    return np.load(path) if path.is_file() else None


def _legacy_hand_to_body(poses: np.ndarray, fps: float, aspect: float) -> bool:
    smoothed = smooth(poses, window=3)
    actions = detect(smoothed, fps, aspect)
    return any(a.id == "hand_to_body" for a in actions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filtro pocket v2: ¿hay hand_to_body?")
    parser.add_argument("poses", type=Path, help="poses_full.npy")
    parser.add_argument(
        "--valid-mask",
        type=Path,
        default=None,
        help="valid_mask.npy (T,) o (T,8)",
    )
    parser.add_argument(
        "--timestamps",
        type=Path,
        default=None,
        help="pose_frame_timestamps.npy",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="pocket_filter_config.json",
    )
    parser.add_argument(
        "--interval",
        type=float,
        nargs=2,
        metavar=("T0", "T1"),
        default=None,
        help="Ventana de evaluación en segundos (gesto motion)",
    )
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--height", type=float, default=1080.0)
    parser.add_argument("--width", type=float, default=None)
    parser.add_argument("-o", "--output", type=Path, default=None, help="eval_pocket_output.json")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--compare-legacy", action="store_true")
    parser.add_argument("--legacy-compat", action="store_true")
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Detalle pocket (parejas, contexto, …). Por defecto solo resumen.",
    )
    parser.add_argument(
        "--whole-clip",
        action="store_true",
        help="Sin ventanas temporales (solo un evaluación en todo el npy).",
    )
    parser.add_argument(
        "--backend",
        choices=("v2", "mix", "scores"),
        default="v2",
        help="v2 | mix | scores (fusión por confianzas v2+legacy+cotidiano).",
    )
    args = parser.parse_args()

    if not args.poses.is_file():
        raise SystemExit(f"No existe: {args.poses}")

    conf: np.ndarray | None
    try:
        poses, conf = load_poses_array(args.poses)
    except ValueError:
        poses = load_poses(args.poses)
        conf = None

    fps, video = fps_and_video(args.poses)
    if args.fps is not None:
        fps = args.fps
    aspect = frame_aspect(video)
    frame_h = args.height
    frame_w = args.width
    if frame_w is None and video is not None and video.is_file():
        import cv2

        cap = cv2.VideoCapture(str(video))
        frame_w = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

    mask_path = args.valid_mask or args.poses.with_name("valid_mask.npy")
    row_mask = _optional_npy(mask_path) if mask_path.is_file() else None

    ts_path = args.timestamps or args.poses.with_name("pose_frame_timestamps.npy")
    timestamps = _optional_npy(ts_path) if ts_path.is_file() else None

    interval = tuple(args.interval) if args.interval else None
    cfg = load_pocket_config(args.config) if args.config else load_pocket_config()
    use_temporal = False if (args.whole_clip or interval is not None) else None

    if args.backend == "scores":
        result = evaluate_pocket_scores(
            poses,
            fps=fps,
            aspect=aspect,
            frame_height=frame_h,
            frame_width=frame_w,
            config=cfg,
            timestamps=timestamps,
            row_mask=row_mask,
            keypoint_conf=conf,
            config_path=args.config,
            use_temporal=use_temporal,
        )
    elif args.backend == "mix":
        result = evaluate_pocket_mix(
            poses,
            fps=fps,
            aspect=aspect,
            frame_height=frame_h,
            frame_width=frame_w,
            config=cfg,
            timestamps=timestamps,
            row_mask=row_mask,
            keypoint_conf=conf,
            config_path=args.config,
            use_temporal=use_temporal,
        )
    else:
        result = evaluate_pocket_with_policy(
            poses,
            fps=fps,
            aspect=aspect,
            frame_height=frame_h,
            frame_width=frame_w,
            config=cfg,
            timestamps=timestamps,
            row_mask=row_mask,
            keypoint_conf=conf,
            interval_s=interval,
            config_path=args.config,
            use_temporal=use_temporal,
        )

    hand_to_body = result.resultado != "INCOMPATIBLE" if args.legacy_compat else result.hand_to_body

    if args.compare_legacy:
        result.legacy_hand_to_body = _legacy_hand_to_body(poses, fps, aspect)

    document = pocket_result_to_dict(result)
    document["poses"] = str(args.poses)
    document["hand_to_body"] = hand_to_body
    document["hand_to_body_backend_config"] = (
        args.backend
        if args.backend in ("mix", "scores")
        else hand_to_body_backend(args.config)
    )
    if args.backend in ("mix", "scores") and result.legacy_hand_to_body is not None:
        document["legacy_hand_to_body"] = bool(result.legacy_hand_to_body)
        document["legacy_hand_to_body_confidence"] = float(
            result.legacy_hand_to_body_confidence
        )
    primary = result.primary_action or (
        "hand_to_body" if hand_to_body else "inconclusive"
    )
    primary_conf = (
        result.primary_action_confidence
        if result.primary_action
        else (result.hand_to_body_confidence if hand_to_body else 0.0)
    )
    document["accion_recomendada"] = primary
    document["accion_recomendada_es"] = _label_action(primary)
    document["accion_confianza_pct"] = round(primary_conf * 100.0, 1)
    document["htb_tier"] = result.htb_tier

    out_path = args.output or args.poses.with_name("eval_pocket_output.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(document, ensure_ascii=False, indent=2))
        return

    _print_summary(
        hand_to_body=hand_to_body,
        result=result,
        poses_path=args.poses,
        fps=fps,
        config_path=args.config,
    )
    if args.backend in ("mix", "scores"):
        leg = (
            "sí"
            if result.legacy_hand_to_body
            else ("no" if result.legacy_hand_to_body is not None else "?")
        )
        lconf = float(result.legacy_hand_to_body_confidence)
        print(
            f"  Backend {args.backend}: legacy={leg} ({lconf:.0%})  "
            f"regla={result.context_veto or '—'}"
        )
    print(f"JSON: {out_path}")

    if not args.verbose:
        return

    print("── Detalle ──")
    print(f"Backend:         {document['hand_to_body_backend_config']}")
    print(f"Pocket:          {result.resultado}  ·  filter_fp_safe={'sí' if result.filter_fp_safe else 'no'}")
    if result.cotidian_seconds:
        parts = [f"{_label_action(k)} {v:.1f}s" for k, v in sorted(result.cotidian_seconds.items())]
        print(f"HAR cotidiano:   {', '.join(parts)}")
    print(
        f"Contexto ventana: walk {result.ctx_walk_frac:.0%}  "
        f"stop {result.ctx_stop_frac:.0%}  "
        f"manos lejos {result.ctx_hands_away_frac:.0%}"
    )
    if result.best_pair:
        bp = result.best_pair
        print(f"Mejor pareja:     {bp.wrist}→bolsillo_{bp.pocket}  Δd={bp.approach_delta}")
    if result.pairs:
        print()
        print("Parejas:")
        for p in result.pairs:
            tag = f"{p.wrist}→bolsillo_{p.pocket}"
            extra = ""
            if p.verdict == "COMPATIBLE" and p.d_entrada is not None:
                if p.t_origen is not None and p.d_origen is not None:
                    extra = f"  t {p.t_origen:.2f}→{p.t_entrada:.2f}  d {p.d_origen:.2f}→{p.d_entrada:.2f}"
                else:
                    extra = f"  entrada t={p.t_entrada:.2f}  d_min={p.d_min}"
            print(f"  {tag:22} {p.verdict:14} {p.motivo}{extra}")
    htb = document.get("hand_to_body_detail")
    if htb:
        print()
        print("hand_to_body_detail:")
        print(json.dumps(htb, ensure_ascii=False, indent=2))
    if args.compare_legacy and result.legacy_hand_to_body is not None:
        print(f"HAR legacy _hand_to_body: {'sí' if result.legacy_hand_to_body else 'no'}")


if __name__ == "__main__":
    main()