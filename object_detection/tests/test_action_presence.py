from handobj.eval.testset_hoi import (
    action_presence_stats,
    resolve_action_pass,
)


def test_presence_one_hit_per_second_holding():
    # 6 s @ t=1..7, cat=2 (right holding). Second 0: miss; seconds 1-5: hit.
    labels = [
        ("empty", "unknown"),
        ("empty", "holding"),
        ("empty", "holding"),
        ("empty", "empty"),
        ("empty", "holding"),
        ("empty", "holding"),
        ("empty", "holding"),
    ]
    ts = [1.1, 2.0, 2.5, 3.2, 4.0, 5.5, 6.8]
    s = action_presence_stats(
        labels, ts, category_id=2, start_s=1.0, end_s=7.0
    )
    assert s["n_action_seconds"] == 6
    assert s["n_seconds_with_match"] == 4

    info = resolve_action_pass(
        coverage_all=0.0,
        coverage_evaluable=0.0,
        n_evaluable_frames=0,
        min_coverage=0.5,
        pass_metric="presence",
        presence_sec_rate=s["presence_sec_rate"],
        n_seconds_with_match=s["n_seconds_with_match"],
        min_presence_sec_rate=0.5,
        min_presence_seconds=1,
    )
    assert info["pass"] is True


def test_presence_strict_one_per_sec_fails_sparse():
    labels = [
        ("empty", "holding"),
        ("empty", "unknown"),
        ("empty", "unknown"),
        ("empty", "holding"),
    ]
    ts = [1.0, 1.2, 2.5, 4.0]
    s = action_presence_stats(
        labels, ts, category_id=2, start_s=1.0, end_s=5.0
    )
    assert s["n_action_seconds"] == 4
    assert s["n_seconds_with_match"] == 2
    info = resolve_action_pass(
        coverage_all=0,
        coverage_evaluable=0,
        n_evaluable_frames=0,
        min_coverage=0.5,
        pass_metric="presence",
        presence_sec_rate=s["presence_sec_rate"],
        n_seconds_with_match=s["n_seconds_with_match"],
        min_presence_sec_rate=1.0,
    )
    assert info["pass"] is False