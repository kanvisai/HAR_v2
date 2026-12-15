from handobj.io.pose_coords import (
    SPACE_LEGACY,
    SPACE_VIDEO,
    chunk_pose_needs_prep_scale,
    legacy_prep_to_native_scale,
    manifest_pose_row_to_kpts,
    norm_to_jpeg_pixels,
    pose_space_from_meta,
    select_pose_row_and_video_space,
)
import numpy as np


def test_legacy_infer_scaled_to_native_jpeg():
    # x_infer=320 on prep 640, W_nat=1280 → px_native=640; legacy norm = 320/1280=0.25
    x_legacy = 320.0 / 1280.0
    sx, sy = 1280.0 / 640.0, 720.0 / 360.0
    px, py = norm_to_jpeg_pixels(
        x_legacy,
        0.5,
        1280,
        720,
        space=SPACE_LEGACY,
        legacy_sx=sx,
        legacy_sy=sy,
        video_space=True,
    )
    assert px is not None and py is not None
    assert abs(px - 640.0) < 1.0


def test_video_normalized_no_extra_scale():
    px, _ = norm_to_jpeg_pixels(
        0.5,
        0.5,
        1280,
        720,
        space=SPACE_VIDEO,
        legacy_sx=2.0,
        legacy_sy=2.0,
        video_space=True,
    )
    assert px is not None
    assert abs(px - 640.0) < 0.1


def test_legacy_scale_from_meta_defaults():
    sx, sy = legacy_prep_to_native_scale({}, None, jpeg_w=1280, jpeg_h=720)
    assert sx == 1280 / 640
    assert sy == 720 / 360


def test_fixed_folder_without_meta_stays_legacy():
    assert pose_space_from_meta({}, None, chunk_dir_name="chunk_003_fixed") == SPACE_LEGACY
    assert (
        pose_space_from_meta(
            {"pose_coordinate_space": "video_normalized"},
            None,
            chunk_dir_name="chunk_003_fixed",
        )
        == SPACE_VIDEO
    )


def test_dense_jpeg_uses_local_pose_not_merged_overlay():
    local = np.array([[0.5, 0.5, 1.0]])
    overlay = np.array([[0.9, 0.5, 1.0]])
    row, vs, kind = select_pose_row_and_video_space(
        dense_jpeg=True,
        pose_space=SPACE_VIDEO,
        chunk_dir_name="chunk_001_fixed",
        local_pose=local,
        overlay_pose=overlay,
        coord_mode="letterbox",
    )
    assert vs is True
    assert row is local
    assert kind == "local"


def test_half_scale_chunk_needs_prep_scale():
    # Cifras legacy (~mitad): persona real en el centro queda en x,y < 0.5.
    rows = []
    for _ in range(10):
        row = np.array(
            [
                [0.29, 0.31],
                [0.35, 0.31],
                [0.27, 0.38],
                [0.36, 0.38],
                [0.27, 0.45],
                [0.36, 0.44],
                [0.30, 0.45],
                [0.33, 0.45],
            ],
            dtype=np.float64,
        )
        rows.append(row)
    poses = np.stack(rows)
    assert chunk_pose_needs_prep_scale(poses, sx=2.0, sy=2.0)


def test_lower_right_glitch_undoes_double_scale():
    # Persona centrada guardada ya ×2 (0.42→0.84): x*W la manda a la esquina.
    row = np.array(
        [
            [0.84, 0.86],
            [0.90, 0.86],
            [0.82, 0.92],
            [0.92, 0.92],
            [0.82, 0.96],
            [0.90, 0.96],
            [0.84, 0.98],
            [0.88, 0.98],
        ],
        dtype=np.float64,
    )
    kpts, _, tag = manifest_pose_row_to_kpts(
        row,
        1280,
        720,
        pose_space=SPACE_VIDEO,
        pose_space_explicit=True,
        chunk_meta={},
        frames_meta_root=None,
    )
    assert "undo" in tag
    assert abs(float(kpts[0, 0]) - 0.42 * 1280) < 2
    assert abs(float(kpts[0, 1]) - 0.43 * 720) < 2


def test_true_video_norm_does_not_scale():
    rows = []
    for _ in range(10):
        row = np.array(
            [
                [0.46, 0.47],
                [0.54, 0.47],
                [0.45, 0.58],
                [0.56, 0.58],
                [0.45, 0.70],
                [0.55, 0.70],
                [0.48, 0.72],
                [0.52, 0.72],
            ],
            dtype=np.float64,
        )
        rows.append(row)
    poses = np.stack(rows)
    assert not chunk_pose_needs_prep_scale(poses, sx=2.0, sy=2.0)


def test_legacy_dense_uses_overlay_track():
    local = np.array([[np.nan, np.nan, 0.0]])
    overlay = np.array([[0.5, 0.5, 1.0]])
    row, vs, kind = select_pose_row_and_video_space(
        dense_jpeg=True,
        pose_space=SPACE_LEGACY,
        chunk_dir_name="chunk_001",
        local_pose=local,
        overlay_pose=overlay,
        coord_mode="video",
        pose_source="playback",
    )
    assert row is overlay
    assert vs is True
    assert kind == "playback"