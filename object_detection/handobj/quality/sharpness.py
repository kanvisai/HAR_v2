from __future__ import annotations

import cv2
import numpy as np


def laplacian_variance(bgr: np.ndarray, roi: tuple[int, int, int, int] | None) -> float:
    if roi is None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        x0, y0, x1, y1 = roi
        crop = bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())