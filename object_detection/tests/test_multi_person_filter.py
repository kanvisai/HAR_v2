from types import SimpleNamespace

from handobj.eval.testset_hoi import (
    clip_multi_person_in_any_action,
    interval_has_multi_person,
)


def test_interval_multi_person():
    frames = [
        SimpleNamespace(yolo_person_count=1),
        SimpleNamespace(yolo_person_count=2),
    ]
    bad, peak = interval_has_multi_person(frames, max_persons=1)
    assert bad and peak == 2


def test_skip_clip_when_any_action_has_crowd():
    frames = [
        SimpleNamespace(ts_ms=float(i * 1000), yolo_person_count=1) for i in range(10)
    ]
    frames[2] = SimpleNamespace(ts_ms=2000.0, yolo_person_count=2)
    actions = [
        {"start": "00:00", "end": "00:03", "categories": 1},
        {"start": "00:04", "end": "00:08", "categories": 10},
    ]
    skip, peak, trig = clip_multi_person_in_any_action(
        frames,
        actions,
        frame_ts_s=lambda fr: fr.ts_ms / 1000.0,
    )
    assert skip and peak == 2 and trig == 0