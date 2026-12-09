"""Read BGR frames from JPEG paths or mp4 (reuse VideoCapture per file)."""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np


class VideoFrameReader:
    def __init__(self) -> None:
        self._caps: dict[str, cv2.VideoCapture] = {}
        self._last_index: dict[str, int] = {}
        self._lock = threading.Lock()

    def read(self, path: Path, frame_index: int = 0) -> np.ndarray | None:
        path = path.expanduser().resolve()
        if path.suffix.lower() not in (".mp4", ".avi", ".mkv", ".mov"):
            with self._lock:
                return cv2.imread(str(path))
        key = str(path)
        with self._lock:
            cap = self._caps.get(key)
            if cap is None:
                cap = cv2.VideoCapture(key)
                if not cap.isOpened():
                    return None
                self._caps[key] = cap
                self._last_index[key] = -1
            idx = int(frame_index)
            last = self._last_index.get(key, -1)
            if idx != last + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if ok:
                self._last_index[key] = idx
                return bgr
            return None

    def close(self) -> None:
        for cap in self._caps.values():
            cap.release()
        self._caps.clear()
        self._last_index.clear()