from theft_filter.chunk_overlap import (
    ChunkTimeIndex,
    OverlapPair,
    compute_overlap_pair,
    overlap_tree_columns,
)


def test_overlap_by_shared_jpeg_and_time():
    a = ChunkTimeIndex(
        chunk_id="chunk_001",
        export_fps=6.0,
        files=["f_010.jpg", "f_011.jpg", "f_012.jpg"],
        times_s=[1.0, 1.17, 1.33],
        t_start=1.0,
        t_end=1.5,
    )
    b = ChunkTimeIndex(
        chunk_id="chunk_002",
        export_fps=6.0,
        files=["f_012.jpg", "f_013.jpg"],
        times_s=[1.33, 1.5],
        t_start=1.33,
        t_end=1.67,
    )
    p = compute_overlap_pair(a, b)
    assert p.shared_jpeg_count == 1
    assert p.overlap_s > 0
    assert p.tail_frames_in_next >= 1


def test_overlap_tree_row_two_thefts():
    pair = OverlapPair(
        chunk_id="chunk_001",
        next_chunk_id="chunk_002",
        overlap_s=1.0,
        shared_jpeg_count=2,
        shared_jpegs=[],
        tail_frames_in_next=2,
        overlap_t_start=1.0,
        overlap_t_end=2.0,
    )

    class _R:
        def __init__(self, v):
            self.verdict = v
            self.filter_body = {"event": {"release_time_s": 1.5}}

    cols = overlap_tree_columns(
        pair,
        {"chunk_001": _R("tentative_theft"), "chunk_002": _R("tentative_theft")},
    )
    assert cols[1] in ("robo×2", "robo×2_dedup")