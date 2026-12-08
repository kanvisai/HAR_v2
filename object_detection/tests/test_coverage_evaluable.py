from handobj.eval.testset_hoi import action_coverage_stats


def test_coverage_evaluable_excludes_unknown():
    frames = [("holding", "empty")] * 5 + [("unknown", "empty")] * 5
    s = action_coverage_stats(frames, category_id=1)
    assert s["coverage_all_frames"] == 0.5
    assert s["coverage_evaluable"] == 1.0
    assert s["n_evaluable_frames"] == 5