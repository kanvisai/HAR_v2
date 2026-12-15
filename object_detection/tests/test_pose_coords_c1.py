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


def test_direct_scale_does_not_apply_prep_factor():
    # 0.5 del frame no puede convertirse en el borde: eso es el ×(1280/640).
    row = np.tile([0.5, 0.5], (8, 1))
    kpts, _, tag = manifest_pose_row_to_kpts(
        row,
        1280,
        720,
        pose_space=SPACE_VIDEO,
        pose_space_explicit=True,
        chunk_meta={},
        frames_meta_root=None,
        chunk_dir_name="chunk_001",
    )
    assert tag == "video_x_jpeg"
    assert abs(float(kpts[0, 0]) - 640.0) < 0.1
    assert abs(float(kpts[0, 1]) - 360.0) < 0.1


def test_schema_v1_uses_direct_jpeg_scale():
    row = np.tile([0.25, 0.5], (8, 1))
    kpts, _, tag = manifest_pose_row_to_kpts(
        row,
        1280,
        720,
        pose_space=SPACE_VIDEO,
        pose_space_explicit=True,
        chunk_meta={"pose_coordinate_space_schema": "kanvis_pose_chunk_v1"},
        frames_meta_root=None,
        chunk_dir_name="chunk_001",
    )
    assert tag == "video_x_jpeg"
    assert abs(float(kpts[0, 0]) - 320.0) < 0.1
    assert abs(float(kpts[0, 1]) - 360.0) < 0.1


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


def test_link_legacy_rule_on_frame_030_shoulder():
    """frame_030 del piloto: y×720 = 297; legacy con prep 640×360 cae en la esquina."""
    row = np.zeros((8, 2), dtype=np.float64)
    row[0] = (0.470703, 0.413194)
    kpts, _src, rule = manifest_pose_row_to_kpts(
        row,
        1280,
        720,
        pose_space="video_normalized",
        pose_space_explicit=False,
        chunk_meta={},
        frames_meta_root=None,
        projection_rule_id="legacy_infer_xy_over_native_wh_v1",
        prep_wh=(640.0, 360.0),
    )
    assert rule == "legacy_infer_xy_over_native_wh_v1"
    assert abs(float(kpts[0, 0]) - 1205.0) < 1.0
    assert abs(float(kpts[0, 1]) - 595.0) < 1.0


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