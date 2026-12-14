from theft_filter.chunk_overlap import ChunkTimeIndex, compute_overlap_pair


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