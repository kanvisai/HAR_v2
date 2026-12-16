from pathlib import Path

from handobj.io.pose_frame_link import (
    link_keypoints_px_to_kpts,
    link_pose_row_index,
    link_pose_usable,
    load_pose_frame_link_by_file,
)
import numpy as np


def test_link_row_and_unusable(tmp_path: Path) -> None:
    chunk = tmp_path / "chunk_001_fixed"
    chunk.mkdir()
    (chunk / "meta.json").write_text(
        '{"pose_frame_link_v1": "pose_frame_link_v1.json"}',
        encoding="utf-8",
    )
    (chunk / "pose_frame_link_v1.json").write_text(
        """{
  "projection_rule_id": "video_normalized_v1",
  "frames": [
    {"file": "frame_016.jpg", "poses_full_row_index": 32,
     "jpeg_width": 1280, "jpeg_height": 720,
     "shoulder_left_xy": [0.4, 0.5], "shoulder_left_px": [512, 360],
     "pose_usable": true},
    {"file": "frame_017.jpg", "poses_full_row_index": 34,
     "shoulder_left_xy": null, "pose_usable": false}
  ]
}""",
        encoding="utf-8",
    )
    header, by_file = load_pose_frame_link_by_file(chunk, {})
    assert header["projection_rule_id"] == "video_normalized_v1"
    assert link_pose_row_index(by_file["frame_016.jpg"]) == 32
    assert link_pose_usable(by_file["frame_017.jpg"]) is False


def test_link_keypoints_px_array() -> None:
    row = {
        "keypoints_px": [[698.5, 248.0], [800, 250]],
        "jpeg_width": 1280,
        "jpeg_height": 720,
    }
    k = link_keypoints_px_to_kpts(row)
    assert k is not None
    assert abs(k[0, 0] - 698.5) < 0.01 and abs(k[0, 1] - 248.0) < 0.01
