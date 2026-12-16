import json

import cv2
import numpy as np

from handobj.io.session_loader import load_session


def test_overlap_frames_follow_folder_order_not_clip_time(tmp_path):
    chunk = tmp_path / "chunk_001_002"
    frames = chunk / "frames"
    frames.mkdir(parents=True)
    cv2.imwrite(str(frames / "frame_000.jpg"), np.zeros((8, 8, 3), dtype=np.uint8))
    cv2.imwrite(str(frames / "frame_001.jpg"), np.full((8, 8, 3), 255, dtype=np.uint8))
    np.save(chunk / "poses_full.npy", np.zeros((2, 8, 2), dtype=np.float32))
    (chunk / "frames_meta.json").write_text(
        json.dumps(
            {
                "export_fps": 6,
                "frames": [
                    {
                        "file": "frame_000.jpg",
                        "order": 0,
                        "source_index": 0,
                        "clip_time_seconds": 12.0,
                    },
                    {
                        "file": "frame_001.jpg",
                        "order": 1,
                        "source_index": 1,
                        "clip_time_seconds": 1.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    clip = load_session(tmp_path, only_chunk="chunk_001_002", video_sample_fps=None)
    assert [fr.image_path.name for fr in clip.frames] == [
        "frame_000.jpg",
        "frame_001.jpg",
    ]


def test_folder_filename_wins_over_manifest_order(tmp_path):
    """El primer JPEG de la carpeta es el que se pinta, aunque su order sea mayor."""
    chunk = tmp_path / "chunk_001_002"
    frames = chunk / "frames"
    frames.mkdir(parents=True)
    cv2.imwrite(str(frames / "frame_000.jpg"), np.zeros((8, 8, 3), dtype=np.uint8))
    cv2.imwrite(str(frames / "frame_044.jpg"), np.full((8, 8, 3), 255, dtype=np.uint8))
    np.save(chunk / "poses_full.npy", np.zeros((45, 8, 2), dtype=np.float32))
    (chunk / "frames_meta.json").write_text(
        json.dumps(
            {
                "export_fps": 6,
                "frames": [
                    {
                        "file": "frame_044.jpg",
                        "order": 0,
                        "source_index": 0,
                        "clip_time_seconds": 0.0,
                    },
                    {
                        "file": "frame_000.jpg",
                        "order": 44,
                        "source_index": 44,
                        "clip_time_seconds": 7.3,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    clip = load_session(tmp_path, only_chunk="chunk_001_002", video_sample_fps=None)
    assert [fr.image_path.name for fr in clip.frames] == [
        "frame_000.jpg",
        "frame_044.jpg",
    ]
    # En el solape la pose es la fila de ese JPEG en el poses_full de la carpeta.
    assert clip.frames[0].pose_index == 0
    assert clip.frames[1].pose_index == 1


def test_overlap_pose_keeps_source_stride_from_the_first_jpeg(tmp_path):
    """El solape empieza en la fila 0 y avanza el paso del source_index (0, 4, 8).

    El link apunta a la fila del chunk padre y, si se obedece, el esqueleto
    arranca a mitad. Un pose_usable=false de ese link no puede borrar la pose.
    """
    chunk = tmp_path / "chunk_001_002"
    frames = chunk / "frames"
    frames.mkdir(parents=True)
    for i in range(3):
        cv2.imwrite(
            str(frames / f"frame_{i:03d}.jpg"),
            np.zeros((8, 8, 3), dtype=np.uint8),
        )
    poses = np.zeros((97, 8, 2), dtype=np.float32)
    poses[:, :, 0] = np.arange(97, dtype=np.float32)[:, None]
    np.save(chunk / "poses_full.npy", poses)
    (chunk / "frames_meta.json").write_text(
        json.dumps(
            {
                "export_fps": 3,
                "frames": [
                    {
                        "file": f"frame_{i:03d}.jpg",
                        "order": i,
                        "source_index": i * 4,
                        "clip_time_seconds": 4.0 + i / 3.0,
                    }
                    for i in range(3)
                ],
            }
        ),
        encoding="utf-8",
    )
    (chunk / "pose_frame_link_v1.json").write_text(
        json.dumps(
            {
                "projection_rule_id": "video_normalized_v1",
                "frames": [
                    {
                        "file": f"frame_{i:03d}.jpg",
                        "poses_full_row_index": 48 + i * 4,
                        "pose_usable": False,
                    }
                    for i in range(3)
                ],
            }
        ),
        encoding="utf-8",
    )
    mask = np.ones(97, dtype=bool)
    mask[1] = False
    np.save(chunk / "valid_mask.npy", mask)
    clip = load_session(tmp_path, only_chunk="chunk_001_002", video_sample_fps=None)
    assert [fr.pose_index for fr in clip.frames] == [0, 4, 8]
    assert np.isfinite(clip.frames[1].kpts[:, :2]).any()


def test_overlap_ignores_parent_source_offset(tmp_path):
    """Si source_index empieza en 48, 52, 56, la fila local sigue siendo 0, 4, 8."""
    chunk = tmp_path / "chunk_001_002"
    frames = chunk / "frames"
    frames.mkdir(parents=True)
    for i in range(3):
        cv2.imwrite(
            str(frames / f"frame_{i:03d}.jpg"),
            np.zeros((8, 8, 3), dtype=np.uint8),
        )
    np.save(chunk / "poses_full.npy", np.zeros((97, 8, 2), dtype=np.float32))
    (chunk / "frames_meta.json").write_text(
        json.dumps(
            {
                "export_fps": 3,
                "frames": [
                    {
                        "file": f"frame_{i:03d}.jpg",
                        "order": i,
                        "source_index": 48 + i * 4,
                        "clip_time_seconds": 4.0 + i / 3.0,
                    }
                    for i in range(3)
                ],
            }
        ),
        encoding="utf-8",
    )
    clip = load_session(tmp_path, only_chunk="chunk_001_002", video_sample_fps=None)
    assert [fr.pose_index for fr in clip.frames] == [0, 4, 8]


def test_normal_chunk_still_uses_source_index(tmp_path):
    chunk = tmp_path / "chunk_001"
    frames = chunk / "frames"
    frames.mkdir(parents=True)
    cv2.imwrite(str(frames / "frame_000.jpg"), np.zeros((8, 8, 3), dtype=np.uint8))
    np.save(chunk / "poses_full.npy", np.zeros((45, 8, 2), dtype=np.float32))
    (chunk / "frames_meta.json").write_text(
        json.dumps(
            {
                "export_fps": 6,
                "frames": [
                    {
                        "file": "frame_000.jpg",
                        "order": 0,
                        "source_index": 8,
                        "clip_time_seconds": 1.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    clip = load_session(tmp_path, only_chunk="chunk_001", video_sample_fps=None)
    assert clip.frames[0].pose_index == 8
