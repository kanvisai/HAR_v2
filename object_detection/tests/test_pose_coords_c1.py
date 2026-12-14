from handobj.io.pose_coords import (
    SPACE_LEGACY,
    SPACE_VIDEO,
    legacy_prep_to_native_scale,
    norm_to_jpeg_pixels,
)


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