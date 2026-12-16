"""Synthetic timelines for the theft-candidate filter. No GPU."""
from theft_filter.config import FilterConfig
from theft_filter.core import (
    ApproachEvent,
    HarView,
    Obs,
    decide,
    observation_window_bounds,
)


def _cfg_legacy(**kwargs) -> FilterConfig:
    return FilterConfig(concealment_chain=False, **kwargs)


def _frames(
    labels: str,
    fps: float,
    *,
    t0: float = 0.0,
    on_body: bool = False,
    e: float = 0.9,
    body_geom: str = "",
):
    slot = 1.0 / fps
    out = []
    for i, ch in enumerate(labels):
        y = {"H": "H", "E": "E", "U": "U"}[ch]
        bg = (i < len(body_geom) and body_geom[i] == "B") or False
        out.append(
            Obs(
                t0 + i * slot,
                slot,
                y,
                0.0 if y == "U" else e,
                on_body and y == "E",
                body_geom=bg,
                wrist_visible=(y == "E"),
                frame_i=i,
            )
        )
    return out


def _har_approach():
    return HarView(
        state="approach",
        events=[ApproachEvent("right", 0.2, 2.5)],
        wrist_coverage=1.0,
    )


def test_pocket_empty_is_tentative_theft_at_both_rates():
    cfg = _cfg_legacy()
    for fps, hold_n, empty_n in ((6, 6, 4), (3, 3, 2)):
        labels = "H" * hold_n + "E" * empty_n + "E" * hold_n
        result = decide(
            left=_frames("E" * len(labels), fps),
            right=_frames(labels, fps, on_body=True),
            t0=0.0,
            t1=len(labels) / fps,
            har=_har_approach(),
            cfg=cfg,
            next_status="session_ended",
            export_fps=fps,
            chunk_id=f"chunk_{fps}",
        )
        assert result["verdict"] == "tentative_theft", result
        assert result["event"]["release_zone"] == "at_body"
        assert result["confidence"] > 0.5


def test_return_on_one_hand_keeps_the_other():
    cfg = _cfg_legacy()
    fps = 6.0
    # both release after 1s hold + 0.67s empty, then left holds again in the next second
    left_alarm = _frames("H" * 6 + "E" * 6, fps)
    right_alarm = _frames("H" * 6 + "E" * 6, fps, on_body=True)
    t1 = 12 / fps
    left_next = _frames("H" * 6, fps, t0=t1)
    right_next = _frames("E" * 6, fps, t0=t1, on_body=True)
    result = decide(
        left=left_alarm,
        right=right_alarm,
        t0=0.0,
        t1=t1,
        har=_har_approach(),
        cfg=cfg,
        next_left=left_next,
        next_right=right_next,
        next_status="ready",
        export_fps=fps,
    )
    assert result["verdict"] == "tentative_theft", result
    assert "other_hand_returned_holding" in result["limitations"]
    assert result["event"]["hand"] == "right"


def test_same_hand_return_is_false_positive():
    cfg = _cfg_legacy()
    fps = 6.0
    alarm = _frames("H" * 6 + "E" * 6, fps)
    t1 = 12 / fps
    nxt = _frames("H" * 6, fps, t0=t1)
    result = decide(
        left=_frames("E" * 12, fps),
        right=alarm,
        t0=0.0,
        t1=t1,
        har=_har_approach(),
        cfg=cfg,
        next_left=_frames("E" * 6, fps, t0=t1),
        next_right=nxt,
        next_status="ready",
        export_fps=fps,
    )
    assert result["verdict"] == "false_positive", result
    assert result["reason"] == "holding_returns_next_chunk"


def test_flicker_does_not_release():
    cfg = _cfg_legacy()
    fps = 6.0
    labels = "HHHEHHHHHHHHHH"  # one empty frame inside holding, chunk >= 2 s
    result = decide(
        left=_frames("E" * len(labels), fps),
        right=_frames(labels, fps),
        t0=0.0,
        t1=len(labels) / fps,
        har=_har_approach(),
        cfg=cfg,
        next_status="session_ended",
        export_fps=fps,
    )
    assert result["verdict"] == "false_positive", result
    assert result["reason"] == "still_holding"


def test_wrists_not_visible_stays_indeterminate():
    cfg = _cfg_legacy()
    fps = 6.0
    labels = "H" * 8 + "U" * 10
    result = decide(
        left=_frames("E" * len(labels), fps),
        right=_frames(labels, fps),
        t0=0.0,
        t1=len(labels) / fps,
        har=_har_approach(),
        cfg=cfg,
        next_status="session_ended",
        export_fps=fps,
    )
    assert result["verdict"] == "indeterminate"
    assert result["reason"] == "wrists_not_visible"
    assert result.get("policy_fp_candidate") is True
    assert "confidence" not in result


def test_no_approach_shelf_return_is_false_positive():
    cfg = _cfg_legacy()
    fps = 6.0
    labels = "H" * 6 + "E" * 8
    result = decide(
        left=_frames("E" * len(labels), fps),
        right=_frames(labels, fps),
        t0=0.0,
        t1=len(labels) / fps,
        har=HarView(state="no_approach", wrist_coverage=1.0),
        cfg=cfg,
        next_status="not_needed",
        export_fps=fps,
    )
    assert result["verdict"] == "false_positive"
    assert result["reason"] == "no_body_approach"


def test_single_frame_hold_high_conf_between_empty():
    cfg = _cfg_legacy(single_frame_hold_min_score=0.9)
    fps = 6.0
    labels = "E" * 5 + "H" + "E" * 8
    slot = 1.0 / fps

    def timeline(sig: str, *, on_body_empty: bool = False):
        obs = []
        for i, ch in enumerate(sig):
            e = 0.96 if ch == "H" else 0.92
            obs.append(Obs(i * slot, slot, ch, e, on_body_empty and ch == "E"))
        return obs

    result = decide(
        left=timeline("E" * len(labels)),
        right=timeline(labels, on_body_empty=True),
        t0=0.0,
        t1=len(labels) / fps,
        har=_har_approach(),
        cfg=cfg,
        next_status="session_ended",
        export_fps=fps,
    )
    assert result["verdict"] == "tentative_theft", result
    assert result["confidence"] > 0.5


def test_hold_then_back_turn_then_empty_aggregate():
    cfg = _cfg_legacy(
        single_frame_hold_min_score=0.9,
        empty_confirm_after_hold_s=0.34,
    )
    fps = 6.0
    slot = 1.0 / fps
    labels = "H" + "U" * 10 + "E" * 6
    obs = []
    for i, ch in enumerate(labels):
        e = 0.96 if ch == "H" else (0.92 if ch == "E" else 0.0)
        on_body = ch == "E"
        obs.append(Obs(i * slot, slot, ch, e, on_body))
    result = decide(
        left=_frames("U" * len(labels), fps),
        right=obs,
        t0=0.0,
        t1=len(labels) / fps,
        har=_har_approach(),
        cfg=cfg,
        next_status="session_ended",
        export_fps=fps,
        chunk_id="chunk_backturn",
    )
    assert result["verdict"] == "tentative_theft", result


def test_fast_grab_one_holding_frame_at_sixty_pct():
    """Piloto cadena: hold 60% → cuerpo → vacío."""
    cfg = FilterConfig(single_frame_hold_min_score=0.5)
    fps = 6.0
    slot = 1.0 / fps
    labels = "UUH" + "BBU" + "EE" + "UU" + "UU"  # chunk 2.0 s @ 6 fps
    obs = []
    for i, ch in enumerate(labels):
        if ch == "H":
            e, bg = 0.60, False
        elif ch == "E":
            e, bg = 0.88, False
        elif ch == "B":
            e, bg, ch_y = 0.0, True, "U"
            obs.append(
                Obs(
                    i * slot,
                    slot,
                    ch_y,
                    e,
                    False,
                    body_geom=bg,
                    wrist_visible=True,
                    frame_i=i,
                )
            )
            continue
        else:
            e, bg = 0.0, False
        y = {"H": "H", "E": "E", "U": "U"}[ch]
        obs.append(
            Obs(
                i * slot,
                slot,
                y,
                e,
                ch == "E",
                body_geom=bg,
                wrist_visible=(y == "E"),
                frame_i=i,
            )
        )
    result = decide(
        left=_frames("U" * len(labels), fps),
        right=obs,
        t0=0.0,
        t1=len(labels) / fps,
        har=_har_approach(),
        cfg=cfg,
        next_status="session_ended",
        export_fps=fps,
        chunk_id="chunk_fast",
    )
    assert result["verdict"] == "tentative_theft", result
    assert result["hands"]["right"]["outcome"] == "TRANSITION"
    assert result["reason"] == "holding_body_then_empty_same_hand"


def test_holding_while_entering_pocket_then_empty_is_theft():
    """Objeto visible al entrar al bolsillo y la misma mano vacía después."""
    cfg = FilterConfig(single_frame_hold_min_score=0.5)
    fps = 6.0
    slot = 1.0 / fps
    # 17-20 H, 21-22 perdido, 23-24 H y ya en el cuerpo, 25-30 cuerpo,
    # 31-32 no evaluable, 33+ vacía.
    spec = (
        [("H", False, 0.79)] * 4
        + [("U", False, 0.0)] * 2
        + [("H", True, 0.71)] * 2
        + [("U", True, 0.0)] * 6
        + [("U", False, 0.0)] * 2
        + [("E", False, 0.80)] * 4
    )
    obs = [
        Obs(
            i * slot,
            slot,
            y,
            e,
            y == "E",
            body_geom=bg,
            wrist_visible=(y == "E"),
            frame_i=i,
        )
        for i, (y, bg, e) in enumerate(spec)
    ]
    result = decide(
        left=_frames("U" * len(spec), fps),
        right=obs,
        t0=0.0,
        t1=len(spec) / fps,
        har=_har_approach(),
        cfg=cfg,
        next_status="session_ended",
        export_fps=fps,
        chunk_id="chunk_pocket_overlap",
    )
    assert result["verdict"] == "tentative_theft", result
    assert result["hands"]["right"]["outcome"] == "TRANSITION"
    assert result["reason"] == "holding_body_then_empty_same_hand"


def test_chunk_ends_still_holding_not_theft_despite_early_empty():
    """Vacío al mid-chunk y objeto al cierre: no robo en este chunk (sin vacío tras el último H)."""
    cfg = FilterConfig(single_frame_hold_min_score=0.5)
    fps = 6.0
    slot = 1.0 / fps
    n = 48
    right = [
        Obs(i * slot, slot, "U", 0.0, False, False, True, i) for i in range(n)
    ]
    right[28] = Obs(28 * slot, slot, "E", 1.0, False, False, True, 28)
    right[29] = Obs(29 * slot, slot, "E", 1.0, False, False, True, 29)
    for i in range(40, n):
        right[i] = Obs(i * slot, slot, "H", 0.78, False, False, True, i)
    result = decide(
        left=[Obs(i * slot, slot, "U", 0.0, False, frame_i=i) for i in range(n)],
        right=right,
        t0=0.0,
        t1=n * slot,
        har=_har_approach(),
        cfg=cfg,
        next_status="not_needed",
        export_fps=fps,
        chunk_id="chunk_001",
    )
    assert result["verdict"] != "tentative_theft", result
    assert result["hands"]["right"]["reason"] in (
        "no_body_approach_same_hand",
        "chunk_ended_still_holding",
        "empty_not_confirmed_after_body",
    )


def test_hold_then_pocket_on_last_frame_only_is_not_theft():
    """Objeto en un frame y bolsillo en el último: sin frame vacío posterior → no robo."""
    cfg = FilterConfig(single_frame_hold_min_score=0.5)
    fps = 3.0
    slot = 1.0 / fps
    n = 7
    obs = [
        Obs(0, slot, "H", 0.75, False, False, True, 0),
        *[
            Obs(i * slot, slot, "U", 0.0, False, False, True, i)
            for i in range(1, n - 1)
        ],
        Obs((n - 1) * slot, slot, "U", 0.0, False, True, True, n - 1),
    ]
    result = decide(
        left=[Obs(i * slot, slot, "U", 0.0, False, frame_i=i) for i in range(n)],
        right=obs,
        t0=0.0,
        t1=n * slot,
        har=_har_approach(),
        cfg=cfg,
        next_status="not_needed",
        export_fps=fps,
        chunk_id="chunk_tail_pocket",
    )
    assert result["verdict"] != "tentative_theft", result
    assert result["hands"]["right"]["reason"] == "chunk_ended_at_body_no_visible_empty"


def test_concealment_uses_folder_order_when_clip_time_wraps():
    """Como chunk_001_002: tras frame_023 clip_time vuelve a 0 pero el robo sigue en orden JPEG."""
    cfg = FilterConfig(single_frame_hold_min_score=0.5)
    fps = 3.0
    slot = 1.0 / fps
    clip_ts = [7.0 + i * (1.0 / 6.0) for i in range(8)] + [i * 0.1667 for i in range(5)]
    spec = (
        [("H", False, 0.79)] * 4
        + [("U", True, 0.0)] * 2
        + [("U", True, 0.0)] * 2
        + [("E", False, 0.80)] * 5
    )
    obs = [
        Obs(
            clip_ts[i],
            slot,
            y,
            e,
            False,
            body_geom=bg,
            wrist_visible=(y == "E"),
            frame_i=i,
        )
        for i, (y, bg, e) in enumerate(spec)
    ]
    # Sin arreglo: t del vacío (0.3) < último hold (7.x) → no robo
    bad = decide(
        left=[Obs(f.t, slot, "U", 0.0, False) for f in obs],
        right=obs,
        t0=0.0,
        t1=clip_ts[-1] + slot,
        har=_har_approach(),
        cfg=cfg,
        next_status="session_ended",
        export_fps=fps,
        chunk_id="wrap_clip_t",
    )
    assert bad["verdict"] != "tentative_theft", bad
    fixed = [
        Obs(
            i * slot,
            slot,
            o.y,
            o.e,
            o.on_body,
            o.body_geom,
            o.wrist_visible,
            i,
        )
        for i, o in enumerate(obs)
    ]
    t1 = (len(fixed) - 1) * slot + slot
    good = decide(
        left=[Obs(f.t, slot, "U", 0.0, False) for f in fixed],
        right=fixed,
        t0=0.0,
        t1=t1,
        har=_har_approach(),
        cfg=cfg,
        next_status="session_ended",
        export_fps=fps,
        chunk_id="wrap_playback",
    )
    assert good["verdict"] == "tentative_theft", good
    assert good["hands"]["right"]["reason"] == "holding_body_then_empty_same_hand"


def test_not_evaluable_pocket_between_hold_and_empty_is_theft():
    """Como en el visor: objeto, luego bolsillo con HOI no evaluable, luego vacía."""
    cfg = FilterConfig(single_frame_hold_min_score=0.5, min_chunk_duration_s=0.5)
    slot = 1.0 / 3.0
    obs = [
        Obs(0, slot, "H", 0.71, False, False, True, 0),
        Obs(1 * slot, slot, "U", 0.0, False, True, True, 1),
        Obs(2 * slot, slot, "U", 0.0, False, True, True, 2),
        Obs(3 * slot, slot, "E", 0.50, False, False, True, 3),
    ]
    result = decide(
        left=[
            Obs(f.t, slot, "U", 0.0, False, frame_i=f.frame_i) for f in obs
        ],
        right=obs,
        t0=0.0,
        t1=4 * slot,
        har=_har_approach(),
        cfg=cfg,
        next_status="session_ended",
        export_fps=3.0,
        chunk_id="chunk_001_002",
    )
    assert result["verdict"] == "tentative_theft", result
    assert result["hands"]["right"]["outcome"] == "TRANSITION"
    assert result["reason"] == "holding_body_then_empty_same_hand"
    assert result["confidence"] > cfg.threshold


def test_object_lost_then_seen_again_then_pocket_is_theft():
    """Un vacío breve antes del último objeto no anula el bolsillo posterior."""
    cfg = FilterConfig(single_frame_hold_min_score=0.5, min_chunk_duration_s=0.5)
    slot = 1.0 / 3.0
    obs = [
        Obs(0, slot, "H", 0.79, False, False, True, 0),
        Obs(slot, slot, "E", 0.60, False, False, True, 1),
        Obs(2 * slot, slot, "H", 0.71, False, False, True, 2),
        Obs(3 * slot, slot, "U", 0.0, False, True, True, 3),
        Obs(4 * slot, slot, "E", 0.55, False, False, True, 4),
    ]
    result = decide(
        left=[Obs(f.t, slot, "U", 0.0, False, frame_i=f.frame_i) for f in obs],
        right=obs,
        t0=0.0,
        t1=5 * slot,
        har=_har_approach(),
        cfg=cfg,
        next_status="session_ended",
        export_fps=3.0,
        chunk_id="chunk_001_002",
    )
    assert result["verdict"] == "tentative_theft", result
    assert result["hands"]["right"]["reason"] == "holding_body_then_empty_same_hand"


def test_shelf_drop_then_pocket_is_not_theft():
    """Suelta el objeto antes de acercarse al cuerpo; el bolsillo posterior no cuenta."""
    cfg = FilterConfig(single_frame_hold_min_score=0.5)
    fps = 6.0
    slot = 1.0 / fps
    spec = (
        [("H", False, 0.80)] * 4
        + [("E", False, 0.85)] * 4
        + [("U", True, 0.0)] * 4
        + [("E", True, 0.85)] * 4
    )
    obs = [
        Obs(
            i * slot,
            slot,
            y,
            e,
            y == "E",
            body_geom=bg,
            wrist_visible=(y == "E"),
            frame_i=i,
        )
        for i, (y, bg, e) in enumerate(spec)
    ]
    result = decide(
        left=_frames("E" * len(spec), fps, e=0.9),
        right=obs,
        t0=0.0,
        t1=len(spec) / fps,
        har=_har_approach(),
        cfg=cfg,
        next_status="not_needed",
        export_fps=fps,
        chunk_id="chunk_shelf",
    )
    assert result["verdict"] != "tentative_theft", result
    assert result["hands"]["right"]["reason"] == "empty_before_body_same_hand"


def test_concealment_chain_without_body_is_not_theft():
    cfg = FilterConfig(single_frame_hold_min_score=0.5)
    fps = 6.0
    labels = "H" + "U" * 4 + "E" * 8
    result = decide(
        left=_frames("E" * len(labels), fps),
        right=_frames(labels, fps, e=0.85),
        t0=0.0,
        t1=len(labels) / fps,
        har=HarView(state="no_approach", wrist_coverage=1.0),
        cfg=cfg,
        next_status="not_needed",
        export_fps=fps,
    )
    assert result["verdict"] != "tentative_theft"
    assert result["hands"]["right"]["reason"] == "no_body_approach_same_hand"


def test_alarm_window_min_max_when_clip_time_descends_in_folder_order():
    fps = 3.0
    slot = 1.0 / fps
    times = [11.0, 10.0, 9.0, 8.0, 7.0]
    left = [Obs(t, slot, "U", 0.0, False) for t in times]
    t0, t1, _meta = observation_window_bounds(left, export_fps=fps)
    assert t0 == 7.0
    assert t1 - t0 >= 4.0 - 1e-6
    cfg = FilterConfig(single_frame_hold_min_score=0.5)
    result = decide(
        left=left,
        right=left,
        t0=t0,
        t1=t1,
        har=_har_approach(),
        cfg=cfg,
        next_status="session_ended",
        export_fps=fps,
    )
    assert result["reason"] != "insufficient_duration"


def test_alarm_window_uses_frame_span_when_clip_time_wraps():
    """Solape: clip_time del primer y último JPEG casi iguales pero muchos frames."""
    fps = 3.0
    slot = 1.0 / fps
    # clip_time casi flat (reloj ~0,03 s) pero 7 JPEG @ 3 fps → span ≥ 2 s.
    times = [11.30, 11.31, 11.32, 11.33, 11.33, 11.33, 11.33]
    left = [Obs(t, slot, "U", 0.0, False) for t in times]
    t0, t1, meta = observation_window_bounds(left, export_fps=fps)
    assert meta["duration_source"] == "frame_count"
    assert t1 - t0 >= (len(times) - 1) / fps - 1e-6
    assert t1 - t0 > 1.98
    cfg = FilterConfig(single_frame_hold_min_score=0.5)
    spec: list[tuple[str, bool, float]] = [
        ("H", False, 0.71),
        ("U", False, 0.0),
        ("U", False, 0.0),
        ("U", True, 0.0),
        ("E", False, 0.55),
        ("E", False, 0.55),
        ("E", False, 0.55),
    ]
    obs = [
        Obs(
            times[i],
            slot,
            y,
            e,
            False,
            body_geom=bg,
            wrist_visible=(y == "E"),
        )
        for i, (y, bg, e) in enumerate(spec)
    ]
    result = decide(
        left=obs,
        right=obs,
        t0=t0,
        t1=t1,
        har=_har_approach(),
        cfg=cfg,
        next_status="session_ended",
        export_fps=fps,
        chunk_id="chunk_wrap",
    )
    assert result["reason"] != "insufficient_duration", result


def test_short_chunk_is_indeterminate():
    cfg = _cfg_legacy()
    labels = "HE"
    result = decide(
        left=_frames("EE", 6),
        right=_frames(labels, 6),
        t0=0.0,
        t1=2 / 6,
        har=_har_approach(),
        cfg=cfg,
        export_fps=6,
    )
    assert result["verdict"] == "indeterminate"
    assert result["reason"] == "insufficient_duration"
