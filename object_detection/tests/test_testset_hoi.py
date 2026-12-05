from handobj.eval.testset_hoi import frame_matches_category, parse_time_label


def test_parse_time_mm_ss():
    assert parse_time_label("00:03") == 3.0
    assert parse_time_label("01:30") == 90.0


def test_frame_matches():
    assert frame_matches_category("holding", "empty", 1)
    assert not frame_matches_category("empty", "holding", 1)
    assert frame_matches_category("holding", "holding", 3)
    assert frame_matches_category("empty", "empty", 12)