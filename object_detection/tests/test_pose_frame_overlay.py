from pathlib import Path

import numpy as np

from handobj.io.pose_frame_overlay import (
    load_pose_frame_overlay_by_file,
    overlay_pose_usable,
)


def test_overlay_pose_usable_and_load(tmp_path: Path) -> None:
    chunk = tmp_path / "chunk_001"
    chunk.mkdir()
    (chunk / "meta.json").write_text(
        '{"pose_frame_overlay_v1": "pose_frame_overlay_v1.json"}',
        encoding="utf-8",
    )
    (chunk / "pose_frame_overlay_v1.json").write_text(
        """{
  "order_is_jpeg_slot_not_pose_row": true,
  "overlay_consumer_only": true,
  "frames": [
    {"file": "frame_016.jpg", "order": 16, "source_index": 32,
     "finite_kp_count": 0, "valid_mask": false, "pose_usable": false}
  ]
}""",
        encoding="utf-8",
    )
    header, by_file = load_pose_frame_overlay_by_file(chunk, {})
    assert header["order_is_jpeg_slot_not_pose_row"] is True
    row = by_file["frame_016.jpg"]
    assert overlay_pose_usable(row) is False