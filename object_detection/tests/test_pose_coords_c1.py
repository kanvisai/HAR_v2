from handobj.io.pose_coords import (
    SPACE_LEGACY,
    SPACE_VIDEO,
    legacy_prep_to_native_scale,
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